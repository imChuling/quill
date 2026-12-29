"""Note-entry energy model estimated from a single behaviour bank."""

import numpy as np

SHARED = np.array(
    [
        0.04667393,
        -0.31026711,
        0.41590648,
        -0.36574345,
        0.44987912,
        -0.34293984,
        0.09169484,
    ]
)
points = np.r_[0.025, 0.035, 0.045, 0.055, 0.125, 0.135, 0.145, 0.155]


def measure(db):
    # Positive means a quieter entry into a stronger body.
    if not np.isfinite(db).all() or np.median(db[4:]) < -65:
        return None
    return float(np.clip(np.mean(db[4:]) - np.mean(db[:4]), -9, 14))


def features(step, elapsed, gap):
    jump = np.tanh(abs(step) / 5.0)
    space = np.tanh(max(0.0, gap) / 0.095)
    return np.array(
        [
            np.tanh(step / 5.0),
            jump,
            np.tanh(np.log(max(0.06, elapsed) / 0.4)),
            space,
            float(gap >= 0.30),
            float(abs(step) < 0.55),
            jump * float(abs(step) >= 7),
        ]
    )


def fit_take(x, y, prior=SHARED):
    centre = x.mean(0)
    z = x - centre
    residual = y - z @ prior
    mid = float(np.median(residual))
    local = prior + np.linalg.solve(
        z.T @ z + np.eye(x.shape[1]) * 7, z.T @ np.clip(residual - mid, -6, 6)
    )
    return centre, mid, local


def learn(bank):
    ref = getattr(bank, "reference", None)
    if getattr(ref, "levels", None) is None or not getattr(ref, "level_hop", None):
        return None
    rows = []
    grid = np.arange(len(ref.levels))
    for j, v in enumerate(bank.meta):
        if not j or v["dur"] < 0.24:
            continue
        prev = bank.meta[j - 1]
        dt = v["t_on"] - prev["t_on"]
        if dt <= 0:
            continue
        depth = measure(
            np.interp(
                (points + v["t_on"] - ref.level_start) / ref.level_hop,
                grid,
                ref.levels,
                left=np.nan,
                right=np.nan,
            )
        )
        if depth is not None:
            x = features(round(v["midi"]) - round(prev["midi"]), dt, dt - prev["dur"])
            rows.append((x, depth))
        if len(rows) >= 256:
            break
    if len(rows) < 6:
        return None
    return fit_take(*map(np.stack, zip(*rows)))


def prepare(action, stats, profile, q, gap, amount, mode):
    if q is None or getattr(action, "local_kind", None) != "sustain" or amount <= 0:
        return
    if (
        profile is not None
        and getattr(action, "flow75", None) is not None
        and mode != "entry"
    ):
        action.material79 = profile
    if stats is None or mode == "body" or gap >= 1.2:
        return
    centre, mid, beta = stats
    z = features(q.step, q.elapsed, gap) - centre
    offset = (
        0.0
        if mode == "neutral"
        else float(np.clip(z @ (SHARED if mode == "shared" else beta), -5, 5))
    )
    if mode == "reverse":
        offset = -offset
    action.entry79 = dict(
        base=mid,
        offset=offset,
        goal=float(np.clip(mid + 0.65 * offset, -6, 10)),
        wet=min(1.0, amount),
    )


from functools import lru_cache


@lru_cache(maxsize=8)
def window(sr, n):
    t = np.arange(n) / sr
    # A peak at 40 ms, settle before the continuation splice.
    return (
        np.sin(np.pi / 2 * np.clip((t - 0.005) / 0.023, 0, 1))
        * np.sin(np.pi / 2 * np.clip((0.101 - t) / 0.047, 0, 1))
    ) ** 2


def render(y, sr, entry):
    if len(y) < 0.154 * sr:
        return

    def energy(a, b):
        x = y[round(sr * a) : round(sr * b)]
        return 10 * np.log10(1e-12 + float(x @ x) / len(x))

    body = energy(0.118, 0.154)
    front = energy(0.022, 0.058)
    if min(front, body) < -61:
        return
    delta = (
        float(np.clip((body - front - entry["goal"]) * 0.68, -3.2, 2.2)) * entry["wet"]
    )
    n = round(0.102 * sr)
    y[:n] *= 1 + window(sr, n) * np.expm1(delta * np.log(10) / 20)
    entry.update(before=body - front, change=delta)
