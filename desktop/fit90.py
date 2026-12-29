"""Receiver measurements from one capture. Store statistics, never source frames."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.capture_response import KEYS

# Denser during the onset. Ages are in seconds from the detected note boundary.
KNOTS = np.array([0.016, 0.032, 0.054, 0.088, 0.15, 0.26, 0.44, 0.73, 1.18])
WIDTH = np.array([0.010, 0.012, 0.014, 0.022, 0.040, 0.066, 0.100, 0.155, 0.225])


def fit(audio, sr, style, body, bank):
    x = np.asarray(audio)
    if x.ndim == 2:
        x = x.mean(1)
    if body.get("pair"):
        return contacts(x, sr, body["pair"], bank)
    from desktop.voicing import _observe

    with np.load(style, allow_pickle=False) as z:
        notes = json.loads(str(z["meta"]))
        hz = z["reference_hz"]
        hop = float(z["reference_hop"])
    if not len(hz) or not notes:
        return
    from desktop.joint91 import compress, moments

    from desktop.grain92 import fit as grain_fit, residual as grain_residual
    rows, joint, grains = [], [], []
    for note in notes[:: max(1, (len(notes) + 95) // 96)]:
        t = np.arange(0.012, min(1.55, note["dur"] - 0.04), 0.008)
        if len(t) < 22:
            continue
        at = t + note["t_on"]
        f = np.interp(at / hop, np.arange(len(hz)), hz)
        good = (f > 65) & (f < 1700) & (t * f > 4) & ((len(x) / sr - at) * f > 4)
        if good.sum() < 18:
            continue
        pitch = 69 + 12 * np.log2(f[good] / 440)
        key = np.median(pitch)
        ix = np.flatnonzero(good)[abs(pitch - key) < 0.53]
        if len(ix) < 17:
            continue
        raw, conf, ok = _observe(x, sr, at[ix], f[ix])
        power = np.linalg.norm(raw, axis=1).clip(1.0e-8)
        level = 20 * np.log10(power)
        keep = (level > level.max() - 19) & (t[ix] > 0.075) & (t[ix] < 0.33)
        if keep.sum() < 6:
            continue
        db = 20 * np.log10((raw / power[:, None]).clip(0.001))
        q = np.clip((conf - 0.20) * 1.6, 0, 1) * ok
        q *= np.clip((level - level.max() + 23) / 7, 0, 1)[:, None]
        base = np.median(db[keep], 0)
        kernel = np.exp(-0.5 * ((KNOTS[:, None] - t[ix]) / WIDTH[:, None]) ** 2)
        mass = kernel @ q
        shape = (kernel @ (q * (db - base).clip(-12, 12))) / (mass + 0.25)
        # Regress within-note fluctuations only. Remove slow changes and
        # jointly estimate pitch and effort effects so they don't double count.
        a = np.stack([level, 1200 * np.log2(f[ix] / 440)], 1)

        def residual(u):
            return u - gaussian_filter1d(u, 7, axis=0)

        dx = np.clip(residual(a) / [3, 25], -1.6, 1.6)
        dy = residual(db).clip(-7, 7)
        valid = (t[ix] > 0.1) & (level > level.max() - 12)
        w = q * valid[:, None]
        lhs = np.einsum("ti,tj,tk->kij", dx, dx, w)
        rhs = np.einsum("ti,tk,tk->ki", dx, dy, w)
        observation = moments(t[ix], key, a, dy, w, base)
        if observation is not None:
            joint.append(observation)
            item = grain_residual(t[ix], key, dx, dy, w, base)
            if item is not None:
                grains.append(item)
        rows.append((key, base, shape, np.minimum(1, mass / 2), lhs, rhs))
    if len(rows) < 5:
        return
    k, base, shape, rel, lhs, rhs = map(np.asarray, zip(*rows))
    table = []
    for key in KEYS:
        dist = abs(k - key)
        w = np.exp(-0.5 * (dist / 0.70) ** 2)
        w2 = np.exp(-0.5 * (dist / 2.1) ** 2)
        mass = np.einsum("n,ntk->tk", w, rel)
        anchor = (w @ base) / (w.sum() + 1.0e-9)
        delta = np.einsum("n,ntk,ntk->tk", w, rel, shape) / (mass + 0.35)
        trust = np.minimum(1, w.sum() / 1.2) * np.clip((anchor + 49) / 13, 0, 1)
        trust *= np.minimum(1, mass[4:6].mean(0) / 0.6)
        # Local resonance changes rapidly across pitch. Back off on missing keys.
        trust *= np.exp(-0.5 * (dist.min() / 0.62) ** 2)
        mat = np.einsum("n,nkij->kij", w2, lhs) + np.eye(2) * 12
        vec = np.einsum("n,nki->ki", w2, rhs)
        response = np.linalg.solve(mat, vec[..., None])[..., 0].T.clip(-3.5, 3.5)
        table.append(np.vstack([trust, response, anchor + delta]))
    return dict(
        version=1, notes=len(rows), joint91=compress(joint), grain92=grain_fit(grains), table=np.round(table, 4).tolist()
    )


def upper_contacts(blocks, hz, size, step, sr, root, known):
    """Search for weak, repeated high modes coincident with separate contacts.
    Frequencies, strength and onset decay are statistics of the receiver only.
    """
    band = (hz > 4.5 * root) & (hz < min(15 * root, 7700, 0.414 * sr))
    if band.sum() < 8:
        return []
    base = abs(hz - root) < max(65, 0.04 * root)
    win = np.hanning(blocks.shape[1])

    def measure(buf):
        z = abs(np.fft.rfft(buf * win, n=size, axis=1))
        return np.column_stack([z[:, base].max(1), np.linalg.norm(z[:, band], axis=1)])

    a, b = np.concatenate([measure(blocks[i : i + 256]) for i in range(0, len(blocks), 256)]).T
    hits = find_peaks(20 * np.log10(b + 1.0e-9), distance=70, prominence=13)[0]
    freq = hz[band]
    events = []
    for i in hits:
        if (
            i < 14
            or i + 25 >= len(a)
            or b[i] < 0.10 * b.max()
            or b[i] < 2 * np.median(b[i - 13 : i - 6])
        ):
            continue
        ref = np.percentile(a[i - 3 : i + 17], 75)
        if ref < 0.025 * a.max():
            continue
        z = abs(np.fft.rfft(blocks[i - 2 : i + 25] * win, n=size, axis=1))[:, band]
        top = z[:5].max(0)
        for k in find_peaks(top, height=max(0.002 * ref, 0.10 * max(top)), distance=5)[0]:
            f = freq[k]
            g = top[k] / ref
            if not 0.002 < g < 0.17 or any(abs(m[0] * root - f) < 120 for m in known):
                continue
            tail = z[8:22, k].mean()
            loss = np.log(top[k] / max(tail, 1.0e-10)) / (12.5 * step / sr)
            if loss > 4:
                events.append((i, f, g, loss))
    out = []
    for _, f, _, _ in sorted(events, key=lambda e: -e[2]):
        if any(abs(f - v[0] * root) < 130 for v in out):
            continue
        rows = [e for e in events if abs(e[1] - f) < 52]
        if len({v[0] for v in rows}) < 3:
            continue
        _, center, gain, loss = np.median(rows, 0)
        out.append(
            [float(center / root), float(min(0.025, gain)), float(np.clip(loss, 11, 44)), len(rows)]
        )
        if len(out) == 3:
            break
    return out


def contacts(x, sr, pair, bank):
    """Refit existing inharmonic modes on actual strikes, not F0 segments."""
    if not bank or not bank.get("modes"):
        return
    step = max(1, round(0.005 * sr))
    n = 5 * step
    if len(x) < 4 * n:
        return
    root = pair["hz"]
    blocks = np.lib.stride_tricks.sliding_window_view(x[: sr * 55], n)[::step]
    size = 1 << (n - 1).bit_length()
    hz = np.fft.rfftfreq(size, 1 / sr)

    def band(f):
        return abs(hz - f) < max(65, 0.024 * f)

    base = band(root)
    if not base.any():
        return
    result = []
    for ratio, gain, decay, count in bank["modes"]:
        area = band(root * ratio)
        if not area.any() or root * ratio > 0.42 * sr:
            continue
        win = np.hanning(n)

        def measure(buf, win=win, area=area):
            z = abs(np.fft.rfft(buf * win, n=size, axis=1))
            return np.stack([z[:, base].max(1), z[:, area].max(1)], 1)

        a, b = np.concatenate([measure(blocks[i : i + 256]) for i in range(0, len(blocks), 256)]).T
        peaks = find_peaks(20 * np.log10(b + 1.0e-9), distance=60, prominence=12)[0]
        hits = []
        for i in peaks:
            if i < 7 or i + 32 >= len(a) or b[i] < max(0.04 * b.max(), 0.015 * a.max()):
                continue
            ref = np.percentile(a[i - 2 : i + 22], 75)
            if b[i] < 0.055 * ref or ref < 0.018 * a.max():
                continue
            follow = np.maximum(b[i + 3 : i + 31], b[i] * 0.035)
            loss = -np.polyfit(np.arange(3, 31) * step / sr, np.log(follow / b[i]), 1)[0]
            if 2 < loss < 40:
                hits.append((b[i] / ref, loss))
        if len(hits) >= 3:
            g, d = np.median(hits, 0)
            result.append(
                [
                    ratio,
                    float(np.clip(g, 0.55 * gain, min(0.38, 2 * gain))),
                    float(np.clip(d, 2, 24)),
                    len(hits),
                ]
            )
        else:
            result.append([ratio, gain, decay, count])
    if result and result != bank["modes"]:
        from desktop.grain92 import split_balance
        return dict(
            version=1,
            modes=result,
            joint91=dict(version=1, modal=True),
            grain92=split_balance(x, sr, pair),
            upper=upper_contacts(blocks, hz, size, step, sr, root, result),
        )
