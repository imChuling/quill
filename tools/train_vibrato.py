"""Train the vibrato model on the trajectory libraries, with leak-free validation.

Usage (CPU is fine, tiny model):
    python tools/train_vibrato.py                 # grouped CV + final model
    python tools/train_vibrato.py --random-split  # old protocol, numbers only

Training data:
  - vibrato-labeled notes: target = vibrato params extracted from the pitch trajectory
  - plain-labeled notes: target depth = 0 (the model must suppress vibrato)
  - slide notes excluded (different phenomenon)
  Libraries: URMP violin and GuitarSet guitar. The URMP cello library used by the first
  version is not part of this release, and Quill never queries the cello index.

Validation. URMP reuses the same solo recording in several ensemble pieces, so the
violin library holds whole duplicated tracks. A random note-level split puts copies of
a validation note in the training set. Here duplicated tracks are dropped first, then
the split is grouped by piece (URMP) or player (GuitarSet). Cross-validation is 5-fold,
every note is held out exactly once, and the number of epochs is fixed (no selection on
the held-out fold). The model is compared with a constant baseline (training-set median of the
vibrato notes of the same instrument).

Targets are clipped to the model's output range (sigmoid, depth <= 25 cents). About 19%
of the GuitarSet vibrato-labeled notes exceed it (bends and tracking outliers, up to
~1000 cents); unclipped they dominate the squared loss and no output can reach them.

Outputs:
  checkpoints/vibrato_model_dedup.pt   final model, trained on all deduplicated notes
  checkpoints/eval/vibrato_cv.json     held-out metrics
The checkpoint used in the paper, checkpoints/vibrato_model.pt, is never overwritten.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

QUILL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QUILL))

from neural.neural_take import INSTRUMENTS, VIBRATO_INST_IDX  # noqa: E402
from neural.vibrato_model import (  # noqa: E402
    VibratoMLP,
    extract_vib_params,
    note_to_input,
    params_to_target,
)
from tools.eval_join_cost import group_of, load_library, track_of  # noqa: E402

CKPT = QUILL / "checkpoints"
OUT_MODEL = CKPT / "vibrato_model_dedup.pt"
OUT_JSON = CKPT / "eval" / "vibrato_cv.json"
INSTS = ["violin", "guitar"]

ART_PLAIN, ART_VIB = 0, 1
EPOCHS = 300
LR = 1e-3
BATCH = 128
LOSS_W = torch.tensor([1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # depth channel weighted higher
PLAIN_TARGET = np.array([0.55, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
N_BOOT = 1000
# name -> (target channel, unit scale)
PARAMS = {"rate_hz": (0, 10.0), "depth_cents": (1, 25.0), "onset_ratio": (2, 1.0)}


def encode(f, T, inst):
    """Encode library rows. Returns X(N,12), Y(N,8) clipped to [0,1], is_vib(N) and the kept rows (plain and vibrato only)."""
    art = f[:, 6].astype(int)
    rows = np.where((art == ART_PLAIN) | (art == ART_VIB))[0]
    idx = VIBRATO_INST_IDX[inst]
    X = np.stack([note_to_input(*f[i, :7], idx) for i in rows])
    Y = np.stack([params_to_target(extract_vib_params(T[i, 0], float(f[i, 1]))) if art[i] == ART_VIB else PLAIN_TARGET for i in rows])
    return X, np.clip(Y, 0.0, 1.0), art[rows] == ART_VIB, rows


def load_grouped():
    """Deduplicated libraries with grouped folds. Returns X, Y, is_vib, inst(N), group(N), fold(N), info."""
    parts, info = [], {}
    for inst in INSTS:
        f, T, meta, folds, lib_info = load_library(inst)
        X, Y, vib, rows = encode(f, T, inst)
        fold_of = np.empty(len(f), int)
        for k, (_, te) in enumerate(folds):
            fold_of[te] = k
        groups = np.array([f"{inst}:{group_of(inst, track_of(meta[i]))}" for i in rows])
        parts.append((X, Y, vib, np.full(len(rows), inst), groups, fold_of[rows]))
        info[inst] = {"n_vibrato": int(vib.sum()), "n_plain": int((~vib).sum()), "n_groups": lib_info["n_groups"], "duplicate_tracks_dropped": len(lib_info["dropped"])}
        print(f"  {inst}: vib={vib.sum()} plain={(~vib).sum()} groups={lib_info['n_groups']} dropped tracks={len(lib_info['dropped'])}")
    return (*[np.concatenate(c) for c in zip(*parts)], info)


def load_raw():
    """Old protocol data: libraries as stored, duplicates included. Returns X, Y, is_vib, inst(N)."""
    parts = []
    for inst in INSTS:
        d = np.load(str(INSTRUMENTS[inst]["traj"]), allow_pickle=True)
        X, Y, vib, rows = encode(d["features"], d["trajectories"], inst)
        parts.append((X, Y, vib, np.full(len(rows), inst)))
        print(f"  {inst}: vib={vib.sum()} plain={(~vib).sum()}")
    return [np.concatenate(c) for c in zip(*parts)]


def wloss(pred, y):
    return ((pred - y) ** 2 * LOSS_W).mean()


def fit(X, Y, seed, val=None):
    """Train for EPOCHS. With val=(Xv, Yv), keep the best-val weights (old protocol) and return best val loss."""
    torch.manual_seed(seed)
    X, Y = torch.tensor(X), torch.tensor(Y)
    model = VibratoMLP()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, best_state = float("inf"), None
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), BATCH):
            b = perm[s : s + BATCH]
            loss = wloss(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if val is not None:
            model.eval()
            with torch.no_grad():
                v = float(wloss(model(torch.tensor(val[0])), torch.tensor(val[1])))
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict(model, X):
    with torch.no_grad():
        return model(torch.tensor(X)).numpy()


def boot_diff(err_model, err_base, groups, rng):
    """Group bootstrap of mean(err_base) - mean(err_model); positive = model better."""
    gs = np.unique(groups)
    sums = {g: (err_model[groups == g].sum(), err_base[groups == g].sum(), int((groups == g).sum())) for g in gs}
    out = []
    for _ in range(N_BOOT):
        pick = [sums[g] for g in rng.choice(gs, len(gs))]
        m, b, n = (sum(p[i] for p in pick) for i in range(3))
        out.append((b - m) / n)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def cross_validate(X, Y, vib, inst, groups, fold):
    """Held-out predictions for every note, the constant baseline, and the weighted loss per fold."""
    pred, base, fold_loss = np.zeros_like(Y), np.zeros_like(Y), []
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        model, _ = fit(X[tr], Y[tr], seed=k)
        pred[te] = predict(model, X[te])
        fold_loss.append(float(wloss(torch.tensor(pred[te]), torch.tensor(Y[te]))))
        for name in INSTS:
            base[te & (inst == name)] = np.median(Y[tr & vib & (inst == name)], axis=0)
        print(f"  fold {k}: train {tr.sum()}  held-out {te.sum()}  weighted loss {fold_loss[-1]:.4f}", flush=True)
    return pred, base, fold_loss


def summarize(Y, pred, base, vib, inst, groups, fold_loss):
    rng = np.random.default_rng(0)
    res = {"heldout_weighted_loss_mean": float(np.mean(fold_loss)), "heldout_weighted_loss_folds": fold_loss, "vibrato_notes": {}, "plain_notes": {}}
    for name in INSTS:
        m = vib & (inst == name)
        res["vibrato_notes"][name] = {"n": int(m.sum())}
        for pname, (ch, scale) in PARAMS.items():
            e_model = np.abs(pred[m, ch] - Y[m, ch]) * scale
            e_base = np.abs(base[m, ch] - Y[m, ch]) * scale
            res["vibrato_notes"][name][pname] = {
                "mae_model": float(e_model.mean()),
                "mae_constant": float(e_base.mean()),
                "gain_ci95": boot_diff(e_model, e_base, groups[m], rng),
                "pearson_r": float(np.corrcoef(pred[m, ch], Y[m, ch])[0, 1]),
            }
        p = ~vib & (inst == name)
        res["plain_notes"][name] = {"n": int(p.sum()), "predicted_depth_cents_mean": float(pred[p, 1].mean() * 25.0)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-split", action="store_true", help="old protocol: stored libraries, random 90/10 note split, best-val selection; prints the val loss and saves nothing")
    args = ap.parse_args()

    if args.random_split:
        print("Old protocol (duplicates kept, random note split)")
        X, Y, vib, inst = load_raw()
        for seed in range(3):
            perm = np.random.default_rng(seed).permutation(len(X))
            va, tr = perm[: len(X) // 10], perm[len(X) // 10 :]
            model, best = fit(X[tr], Y[tr], seed, val=(X[va], Y[va]))
            err = np.abs(predict(model, X[va]) - Y[va])
            line = "  ".join(
                f"{name} depth {err[vib[va] & (inst[va] == name), 1].mean() * 25:.3f} c, rate {err[vib[va] & (inst[va] == name), 0].mean() * 10:.3f} Hz" for name in INSTS
            )
            print(f"  seed {seed}: best val weighted loss {best:.4f}  val vibrato MAE: {line}", flush=True)
        return

    print("Grouped cross-validation (duplicates dropped, split by piece / player)")
    X, Y, vib, inst, groups, fold, info = load_grouped()
    pred, base, fold_loss = cross_validate(X, Y, vib, inst, groups, fold)
    res = {"data": info, "protocol": f"{len(set(fold))}-fold grouped CV, {EPOCHS} epochs, no selection on held-out fold", **summarize(Y, pred, base, vib, inst, groups, fold_loss)}

    for name in INSTS:
        r = res["vibrato_notes"][name]
        print(f"\n{name} held-out vibrato notes (n={r['n']}):")
        for pname in PARAMS:
            q = r[pname]
            print(f"  {pname:12s} MAE model {q['mae_model']:.3f}  constant {q['mae_constant']:.3f}  gain CI95 [{q['gain_ci95'][0]:+.3f}, {q['gain_ci95'][1]:+.3f}]  r={q['pearson_r']:+.2f}")
        print(f"  plain notes: predicted depth mean {res['plain_notes'][name]['predicted_depth_cents_mean']:.2f} cents")
    print(f"\nheld-out weighted loss: {res['heldout_weighted_loss_mean']:.4f}")

    model, _ = fit(X, Y, seed=0)
    torch.save(model.state_dict(), str(OUT_MODEL))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved: {OUT_MODEL.name}, {OUT_JSON.relative_to(QUILL)}")


if __name__ == "__main__":
    main()
