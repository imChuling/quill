"""Capture a native DDSP instrument on a private copy of the installed model.

Only the final spectral readout learns. The recurrent layers, level prediction
and all biases stay at the research checkpoint. The optional modal bank is estimated separately from the same take.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

METHOD = "native-ddsp-v1"


def native_base(key):
    from desktop.match import model_info
    from neural.neural_take import USER_DDSP_DIR

    info = model_info(key)
    if info.get("method") != METHOD:
        return ""
    path = USER_DDSP_DIR / (key[5:] + ".pt")
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["model_sha256"]:
        raise ValueError("Native model changed. Restore this capture from backup.")
    return info["base"]


def windows(hz, level, audio, hop):
    """Non-overlapping windows. Reserve the last portion for model selection."""
    import torch

    width = 80
    good = []
    for i in range(0, hz.shape[1] - width + 1, width):
        f = hz[0, i : i + width, 0]
        if ((f > 65) & (f < 1850)).float().mean() >= 0.7:
            good.append(i)
    if len(good) < 5:
        raise ValueError("Need more pitched sound. Record a clean solo phrase of 8–20 seconds.")

    def batch(rows):
        return tuple(
            torch.cat([x[:, i * h : (i + width) * h] for i in rows])
            for x, h in ((hz, 1), (level, 1), (audio, hop))
        )

    hold = min(8, max(1, len(good) // 4))
    return batch(good[:-hold]), batch(good[-hold:])


def fit(model, train, valid, *, steps=60):
    import torch

    from neural.ddsp import multiscale_spectral_loss

    model.eval().requires_grad_(False)
    weight = model.dec.out.weight
    weight.requires_grad_(True)
    original = weight.detach().clone()
    optimizer = torch.optim.Adam([weight], lr=0.00065)
    rng = torch.Generator().manual_seed(341)

    def loss(f, l, y):
        # Use the playback noise settings and compare spectral shape at
        # equal energy, so microphone gain cannot be learned as timbre.
        x = model(f, l, noise_gain=0.6, noise_gate_db=-1.0)

        def scale(v):
            return v * 0.08 / v.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

        return multiscale_spectral_loss(scale(x), scale(y))

    @torch.no_grad()
    def score():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(981)
            return float(loss(*valid))

    initial = best = score()
    selected = original
    pick = 0
    for step in range(1, steps + 1):
        idx = torch.randperm(len(train[0]), generator=rng)[:4]
        optimizer.zero_grad(set_to_none=True)
        err = loss(*(x[idx] for x in train))
        if not torch.isfinite(err):
            raise ValueError("Non-finite training loss")
        err.backward()
        weight.grad[0].zero_()
        optimizer.step()
        with torch.no_grad():
            # Project each readout back into a small neighbourhood of the
            # original model. The amplitude row is exactly frozen.
            change = weight - original
            change[0].zero_()
            change /= (change.norm(dim=1, keepdim=True) / 0.105).clamp_min(1.0)
            weight.copy_(original + change)
        if step % 10 == 0 or step == steps:
            candidate = score()
            if candidate < best:
                best, selected, pick = candidate, weight.detach().clone(), step
    if not pick or initial - best < 0.002 * initial:
        raise ValueError(
            "No reliable improvement. Instant tone and behavior saved. Try a closer base or longer take."
        )
    with torch.no_grad():
        weight.copy_(selected)
    return dict(
        steps=steps,
        selected_step=pick,
        initial_loss=initial,
        selection_loss=best,
        train_windows=len(train[0]),
        selection_windows=len(valid[0]),
    )


def worker(src, folder):
    import soundfile as sf
    import torch

    from neural.ddsp import DDSP, HOP, extract_features

    torch.set_num_threads(2)
    torch.manual_seed(173)
    audio, sr = sf.read(folder / "take.wav", dtype="float32")
    automatic = src.name == "candidates.json"
    if automatic:
        from desktop.generalize import measurements, rank
        paths = json.loads(src.read_text())
        observed = measurements(audio, sr, folder / "style.npz")
        ranking = rank(paths, observed)
    else:
        paths = {"manual": src}
        ranking = {"manual": 0.0}
    from desktop.spectral_detail import calibrate

    trials = {}
    fitted = {}
    candidates = list(ranking)
    if automatic and "violin" in ranking:
        # Always measure the previous UI default on this same take.
        candidates.remove("violin")
        candidates.insert(0, "violin")
    for index, candidate in enumerate(candidates):
        torch.manual_seed(173)
        state = torch.load(paths[candidate], map_location="cpu", weights_only=True)
        model = DDSP(dropout=0.0)
        model.load_state_dict(state)
        if candidate == candidates[0]:
            train, valid = windows(*extract_features(audio, sr), HOP)
        try:
            result = fit(model, train, valid)
        except ValueError as exc:
            if not automatic or not str(exc).startswith("No reliable improvement"):
                raise
            continue
        extra = calibrate(model.dec, audio, sr, folder / "style.npz")
        if not automatic:
            break
        from desktop.generalize import audition
        played = audition(model, candidate, valid, extra["drive"])
        # Spectrum during ordinary playback, DDSP selection loss and timbre
        # agreement on the stable notes. No information from later recordings.
        cost = .6 * played + .4 * result["selection_loss"] + 2 * ranking[candidate]
        if not torch.isfinite(torch.tensor(cost)):
            continue
        trials[candidate] = dict(played=played, selection=result["selection_loss"], cost=cost)
        fitted[candidate] = state, model, result, extra
        if len(trials) >= 2 and index >= max(candidates.index(k) for k in list(ranking)[:2]):
            break
    if automatic:
        if not fitted:
            raise ValueError("No base improved reliably. Instant tone and behavior saved.")
        from desktop.generalize import choose
        candidate = choose(trials)
        state, model, result, extra = fitted[candidate]
        result.update(automatic=True, selected_base=candidate, base_scores=ranking, auditions=trials)
    from desktop.resonance import encode, learn

    profile = learn(model.dec, audio, sr, folder / "style.npz", extra["drive"])
    from desktop import residual_fit, voicing
    response = encode(profile)
    style = folder / "style.npz"
    result.update(detail_version=2, resonance=response, **extra)
    from desktop.articulation import capture_scale
    scale = capture_scale(audio, sr, style)
    if scale is not None:
        result["articulation_db"] = scale
    if response:
        result["voicing"] = voicing.learn(model, audio, sr, style, extra["drive"], response)
        result["residual"] = residual_fit.learn(model, audio, sr, style, extra["drive"], response)
    observed89 = None
    if automatic:
        from desktop.generalize import balance
        result["balance"] = balance(model, candidate, observed, result)
        from desktop.register import learn as learn_register
        result["register"] = learn_register(observed)
        if result["register"]:
            from desktop.dynamic import learn as learn_dynamic
            result["dynamic"] = learn_dynamic(model, candidate, result, audio, sr, style)
        from desktop.acoustics import learn as learn_acoustics
        result["acoustics"] = learn_acoustics(audio, sr, style)
        if result["acoustics"]:
            from desktop.acoustics import observations
            from desktop.capture_response import fit as fit_response
            observed89 = observations(audio, sr, style)
            result["capture_spectrum"] = fit_response(observed89)
            from desktop.material79 import learn as learn_material
            import numpy as np
            dynamics = []
            material = learn_material(audio, sr, style, dynamics=dynamics)
            if material is not None and len(dynamics) >= 3 and np.isfinite(dynamics).all():
                result["motion80"] = float(np.clip(np.median(dynamics), -3., 3.))
            if material is not None:
                result["material79"] = material
        if result["acoustics"]:
            from desktop.span import learn as learn_span
            result["span"] = learn_span(audio, sr, style, folder.parent.parent / "span.npz")
            from desktop.continuum import learn as learn_continuous
            result["continuous"] = learn_continuous(
                audio, sr, style, result["span"], folder.parent.parent / "continuum.npz"
            )
            from desktop.contrast import learn as learn_contrast
            contrast = learn_contrast(
                audio, sr, style, result["continuous"], folder.parent.parent / "contrast.npz"
            )
            if contrast is not None:
                result["contrast"] = contrast
            if result["continuous"]:
                from desktop.phase_response import learn as learn_phase
                phase = learn_phase(audio, sr, style)
                if phase is not None:
                    result["phase_response"] = phase
    from desktop.modal73 import learn as learn_modes
    from desktop.support74 import profile
    result["support74"] = profile(style)
    modes = learn_modes(audio, sr)
    if modes:
        result["modal73"] = modes
    if automatic:
        from desktop.body89 import capture
        data = capture(observed89, audio, sr, bool(modes and (result["support74"] or {}).get("free")))
        if data:
            result["body89"] = data
            from desktop.fit90 import fit as fit_detail
            detail = fit_detail(audio, sr, style, data, modes)
            if detail:
                result["detail90"] = detail
    for name, t in model.state_dict().items():
        if name == "dec.out.weight":
            assert torch.equal(t[0], state[name][0]) and not torch.equal(t, state[name])
        else:
            assert torch.equal(t, state[name])
    torch.save(model.state_dict(), folder / "result.pt")
    (folder / "fit.json").write_text(json.dumps(result, allow_nan=False))


def save_native(base, name, audio, rate, style, digest, tone, token):
    import soundfile as sf

    from desktop.capture_pairs import library_lock
    from neural.neural_take import INSTRUMENTS, USER_DDSP_DIR
    from snapshot import load_snapshot

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    from neural.neural_take import available_instruments
    names = available_instruments() if base == "auto" else [base]
    paths = {k: INSTRUMENTS[k]["ckpt"].resolve() for k in names}
    checksums = {k: sha(p) for k, p in paths.items()}
    USER_DDSP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=USER_DDSP_DIR) as temp:
        folder = Path(temp).resolve()
        sf.write(folder / "take.wav", audio, rate, subtype="FLOAT")
        payload = style.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise RuntimeError("Behavior changed before calibration")
        (folder / "style.npz").write_bytes(payload)
        if base == "auto":
            src = folder / "candidates.json"
            src.write_text(json.dumps({k:str(p) for k,p in paths.items()}))
        else:
            src = paths[base]
        cmd = [sys.executable, "-B", "-s", "-m", "desktop.native_capture", str(src), str(folder)]
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=480,
        )
        if result.returncode:
            raise RuntimeError(
                (result.stderr.strip() or "Native DDSP job stopped").splitlines()[-1]
            )
        stats = json.loads((folder / "fit.json").read_text())
        if base == "auto":
            base = stats.pop("selected_base")
        spec = INSTRUMENTS[base]
        src, checksum = paths[base], checksums[base]
        meta = dict(
            method=METHOD,
            name=name,
            base=base,
            base_sha256=checksum,
            capture_id=token,
            envelope=spec["envelope"],
            behavior_sha256=digest,
            model_sha256=sha(folder / "result.pt"),
            **stats,
        )
        (folder / "result.json").write_text(json.dumps(meta, allow_nan=False))
        with library_lock:
            if (
                sha(src) != checksum
                or sha(style) != digest
                or load_snapshot(tone)["meta"].get("capture_id") != token
            ):
                raise RuntimeError("Source changed during native training")
            target = USER_DDSP_DIR / (name + ".pt")
            os.link(folder / "result.pt", target)
            try:
                os.link(folder / "result.json", USER_DDSP_DIR / (name + ".json"))
            except Exception:
                target.unlink()
                raise
    for field in ("resonance", "residual", "voicing", "balance"):
        if field != "balance" or field in stats:
            stats[field] = bool(stats.get(field))
    if "detail90" in stats:
        stats["detail90"] = True
    if "body89" in stats:
        stats["body89"] = True
    if "capture_spectrum" in stats:
        stats["capture_spectrum"] = bool(stats["capture_spectrum"])
    return dict(ok=True, key="ddsp:" + name, base=base, native=True, **stats)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]))
