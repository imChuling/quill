"""Local single-recording calibration of a private copy of a research DDSP voice."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

METHOD = "harmonic-match-v1"


def model_info(key):
    from neural.neural_take import USER_DDSP_DIR

    if key.startswith("ddsp:"):
        try:
            data = json.loads((USER_DDSP_DIR / (key[5:] + ".json")).read_text())
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def matched_base(key):
    from desktop.hybrid_capture import METHOD as HYBRID
    data = model_info(key)
    return data.get("base", "") if data.get("method") in (METHOD, HYBRID) else ""


def partials(audio, rate, track, hop, rows, limit, ceiling):
    """One vote per note. Exclude attacks, releases and unstable pitch estimates."""
    samples = []
    for row in rows[::max(1, len(rows)//100)]:
        windows = []
        for frac in (.26, .4, .54, .68):
            t = row["t_on"] + frac * row["dur"]
            j = round(t / hop)
            pitch = track[max(0, j-3):j+4]
            pitch = pitch[np.isfinite(pitch) & (pitch > 70)]
            if len(pitch) < 5 or max(pitch) > 1.06 * min(pitch):
                continue
            f = float(np.median(pitch))
            half = round(rate * min(.042, row["dur"] * .24))
            i = round(t * rate)
            if i < half or i+half > len(audio) or 2*half*f < 7*rate:
                continue
            y = audio[i-half:i+half] * np.hanning(2*half)
            size = 1 << (4*half-1).bit_length()
            a = abs(np.fft.rfft(y, size))
            if not np.isfinite(a).all() or a.max() < 1e-5:
                continue
            # Reject ambiguous, noisy windows. Allow a weak fundamental.
            bins = f * size / rate
            peak = a.argmax() / bins
            if abs(peak - round(peak)) > .16 or peak < .8:
                continue
            values = np.full(limit, np.nan)
            for k in range(1, limit+1):
                width = min(.28*bins, max(2., .019*k*bins))
                if k*f > min(ceiling, .46*rate):
                    break
                values[k-1] = a[round(k*bins-width):round(k*bins+width)+1].max()
            if np.isfinite(values).sum() >= 3 and np.nanmax(values) > .5*a.max():
                windows.append((f, values / np.linalg.norm(np.nan_to_num(values))))
        if windows:
            n = min(np.isfinite(v).sum() for _, v in windows)
            samples.append((np.median([f for f, _ in windows]),
                            np.median([v[:n] for _, v in windows], axis=0)))
    if not samples:
        raise ValueError("No stable harmonic frames. Try a clean solo phrase with longer notes.")
    return samples


def calibrate(dec, samples, anchor=None):
    """Use the actual decoder as a monotone function of each output bias.

    Compare the same pitches at a common level, then solve for a bounded,
    pitch-independent correction. No recorded pitch or timing goes in the model.
    """
    import torch

    # The same steady window the musician chose in Capture provides a
    # local colour reference. Other notes provide independent support.
    count = int(np.median([len(v) for _, v in samples]))
    n = len(samples)
    if anchor is not None:
        samples = [*samples, anchor]
    hz = torch.tensor([f for f, _ in samples], dtype=torch.float32)[:, None, None].expand(-1, 40, 1)
    bias = dec.out.bias[1:1+count]

    def predict():
        return dec(hz, torch.zeros_like(hz))[1][:, -8:, :count].mean(1)

    with torch.no_grad():
        original = bias.clone()
        before = predict()
        measured = np.full((len(samples), count), np.nan)
        for j, (_, v) in enumerate(samples):
            measured[j, :len(v)] = v[:count]
        # Relative log-amplitude. Preserve residual colour, supported pitch
        # response and all out-of-band parameters of the original model.
        target = torch.tensor(measured, dtype=before.dtype)

        def residual(h):
            h = h / torch.linalg.vector_norm(h, dim=1, keepdim=True).clamp_min(1e-6)
            return 20 * (target.clamp_min(.005).log10() - h.clamp_min(.005).log10())

        diff = residual(before)
        profile = diff[:n].nanmedian(dim=0).values
        if anchor is not None:
            profile = torch.where(torch.isfinite(diff[-1]), .5*(profile + diff[-1]), profile)
        delta = .9 * profile.clamp(-14., 14.)
        goal = before * 10**(delta/20)
        lo, hi = original - 1.6, original + 1.6
        for _ in range(13):
            bias.copy_((lo+hi)*.5)
            small = (predict() < goal).float().mean(0) > .5
            lo, hi = torch.where(small, bias, lo), torch.where(small, hi, bias)
        bias.copy_(torch.where(delta.abs() < .2, original, bias))
        after = predict()
        def error(x):
            d = residual(x).abs()
            mean = torch.nanmean(d[:n])
            return float(mean if anchor is None else .5*(mean + torch.nanmean(d[-1])))

        errors = [error(x) for x in (before, after)]
        if not np.isfinite(errors).all() or errors[1] > errors[0]:
            raise ValueError("Cannot improve this spectral fit. Try a closer base or a cleaner take.")
        return dict(notes_used=n, anchored=anchor is not None, harmonics=count, changed=int((bias != original).sum()),
                    error_db_before=errors[0], error_db_after=errors[1])


def save_match(base, name, audio, rate, style, digest, tone, token, *, hybrid=False):
    import torch
    from desktop.capture_pairs import library_lock
    from neural.ddsp import SR
    from neural.neural_take import INSTRUMENTS, NeuralTake, USER_DDSP_DIR
    from snapshot import load_snapshot

    source = INSTRUMENTS[base]["ckpt"]
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    # A fresh instance owns these parameters. Never mutate the live model.
    model = NeuralTake(device="cpu", ui_timbres=False).voice(base).model.eval()
    with np.load(style, allow_pickle=False) as data:
        samples = partials(audio, rate, data["reference_hz"], float(data["reference_hop"]),
                           json.loads(str(data["meta"])), model.dec.n_harm, SR*.45)
    from synth.instrument import build_instrument

    snap = load_snapshot(tone)
    if snap["meta"].get("texture"):
        raise ValueError("Use a pitched Capture for Match, or play the instant texture.")
    inst = build_instrument(snap)
    f = float(inst.f0_ref)
    anchor = None
    if 70 < f < SR*.15:
        v = np.array(inst.H_steady[:int(SR*.45/f)], dtype=float)
        if len(v) >= 3 and np.isfinite(v).all() and np.linalg.norm(v) > 1e-7:
            anchor = f, v / np.linalg.norm(v)
    extension = None
    if hybrid:
        from desktop.hybrid_capture import analyze
        with np.load(style, allow_pickle=False) as data:
            extension = analyze(audio, rate, data["reference_hz"], float(data["reference_hop"]),
                                json.loads(str(data["meta"])), snap)
    stats = calibrate(model.dec, samples, anchor)
    meta = dict(method=METHOD, name=name, base=base, base_sha256=checksum, capture_id=token,
                envelope=INSTRUMENTS[base]["envelope"], steps=0, behavior_sha256=digest, **stats)
    USER_DDSP_DIR.mkdir(parents=True, exist_ok=True)
    dest = USER_DDSP_DIR / (name + ".pt")
    with tempfile.TemporaryDirectory(dir=USER_DDSP_DIR) as tmp:
        staged = Path(tmp) / dest.name
        torch.save(model.state_dict(), staged)
        if extension is not None:
            from desktop.hybrid_capture import METHOD as HYBRID
            np.savez_compressed(staged.with_suffix(".npz"), **extension)
            meta.update(method=HYBRID, bodies=len(extension["frequency"]),
                        profile_sha256=hashlib.sha256(staged.with_suffix(".npz").read_bytes()).hexdigest())
        staged.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        with library_lock:
            if (load_snapshot(tone)["meta"].get("capture_id") != token
                    or hashlib.sha256(style.read_bytes()).hexdigest() != digest
                    or hashlib.sha256(source.read_bytes()).hexdigest() != checksum):
                raise RuntimeError("Capture or base changed during matching.")
            # The existing loader needs JSON and PT. Publish JSON last.
            created = []
            try:
                for suffix in ([".npz"] if hybrid else []) + [".pt", ".json"]:
                    target = dest.with_suffix(suffix)
                    os.link(staged.with_suffix(suffix), target)
                    created.append(target)
            except Exception:
                for item in reversed(created):
                    item.unlink()
                raise
    return {"ok": True, "base": base, "key": "ddsp:" + name, "hybrid": hybrid, **stats}
