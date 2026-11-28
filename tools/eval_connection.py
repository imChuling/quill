"""Can connection articulation be predicted from score context? On held-out pieces, compare each predictor's dip depth at note changes with the real value.

Data: the deduplicated URMP violin / trumpet behavior libraries and the dip depths measured by tools/extract_connections.py.
Grouped 5-fold cross-validation by piece. Metrics:
  r      Pearson correlation with the real dip (per-boundary accuracy)
  MAE    mean absolute error (dB)
  W1     Wasserstein-1 distance between predicted and real distributions (overall shape; regression to the mean makes it worse)
  AUC    separation of "detached" (dip >10 dB) from "legato"

Predictors:
  const        training-set median (a calibrated fixed rule; the current renderer is of this kind)
  gap_only     score gap only (gradient boosting)
  knn1 / knn8  nearest neighbors on boundary context (k=1 keeps the distribution; the k=8 median is more accurate but flatter)
  gbm          gradient boosting, full context
  *_nogap      as above without the gap (matches MIDI input quantized to full legato)
  via_notes    the existing per-note retrieval: use the dips of the source notes selected on either side (articulation "follows the notes")

Cross-instrument: train on violin, predict on trumpet (and the reverse), to test whether connection patterns transfer.

Run: python tools/eval_connection.py
Output: checkpoints/eval/connection_results.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

QUILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUILL))

from tools.eval_join_cost import Lib, load_library, neighbors, track_of  # noqa: E402

LIB_FILE = {"violin": "urmp_vn_connections.npz", "trumpet": "urmp_tpt_connections.npz"}
DETACHED_DB = 10.0
N_BOOT = 300


def load(inst):
    """→ library (deduplicated), folds, row-aligned dip_in/dip_out, boundary table."""
    f, T, meta, folds, _ = load_library(inst)
    c = np.load(str(QUILL / "checkpoints" / LIB_FILE[inst]), allow_pickle=True)
    row = {(str(t), int(n)): i for i, (t, n) in enumerate(zip(c["track"], c["note_idx"]))}
    idx = np.array([row[(track_of(m), int(m["note_idx"]))] for m in meta])
    dip_in, dip_out = c["dip_in"][idx], c["dip_out"][idx]
    ivn, _, nxt = neighbors(f, meta)
    a = np.where((nxt >= 0) & np.isfinite(dip_out))[0]
    b = nxt[a]
    art_a, art_b = f[a, 6].astype(int), f[b, 6].astype(int)
    X = np.column_stack(
        [
            np.clip(f[b, 2], -0.3, 0.5),  # gap (column 0, dropped for nogap)
            ivn[a],
            np.abs(ivn[a]),
            np.log(f[a, 1]),
            np.log(f[b, 1]),
            f[a, 0],
            *[(art_a == k).astype(float) for k in range(3)],
            *[(art_b == k).astype(float) for k in range(3)],
        ]
    )
    tracks = np.array([track_of(meta[i]) for i in a])
    return dict(f=f, T=T, meta=meta, folds=folds, dip_in=dip_in, dip_out=dip_out, a=a, b=b, X=X, y=dip_out[a].astype(float), tracks=tracks)


def knn_predict(Xtr, ytr, Xte, k):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    nb = NearestNeighbors(n_neighbors=k).fit((Xtr - mu) / sd)
    _, j = nb.kneighbors((Xte - mu) / sd)
    return np.median(ytr[j], axis=1)


def fit_predict(Xtr, ytr, Xte):
    """→ {predictor name: predictions} (excluding via_notes)."""
    out = {"const": np.full(len(Xte), np.median(ytr))}
    out["gap_only"] = HistGradientBoostingRegressor(random_state=0).fit(Xtr[:, :1], ytr).predict(Xte[:, :1])
    for tag, cols in [("", slice(0, None)), ("_nogap", slice(1, None))]:
        out[f"knn1{tag}"] = knn_predict(Xtr[:, cols], ytr, Xte[:, cols], 1)
        out[f"knn8{tag}"] = knn_predict(Xtr[:, cols], ytr, Xte[:, cols], 8)
        out[f"gbm{tag}"] = HistGradientBoostingRegressor(random_state=0).fit(Xtr[:, cols], ytr).predict(Xte[:, cols])
    return out


def metrics(y, p):
    return {
        "r": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else 0.0,
        "mae": float(np.abs(y - p).mean()),
        "w1": float(wasserstein_distance(y, p)),
        "auc": float(roc_auc_score(y > DETACHED_DB, p)) if np.std(p) > 0 else 0.5,
    }


def with_ci(y, p, tracks, rng):
    """Point estimate and 95% CI from resampling tracks."""
    pt = metrics(y, p)
    groups = [np.where(tracks == t)[0] for t in np.unique(tracks)]
    boots = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots.append(metrics(y[idx], p[idx]))
    return {k: {"point": pt[k], "ci95": [float(np.percentile([b[k] for b in boots], q)) for q in (2.5, 97.5)]} for k in pt}


def within(inst, D, rng):
    preds = {}
    order = []
    for tr, te in D["folds"]:
        in_tr, in_te = np.isin(D["a"], tr), np.isin(D["a"], te)
        Xtr, ytr, Xte = D["X"][in_tr], D["y"][in_tr], D["X"][in_te]
        p = fit_predict(Xtr, ytr, Xte)
        # via_notes: run the current per-note retrieval on each side and take the selected source notes' own dips
        lib = Lib(D["f"][tr], D["T"][tr], [D["meta"][i] for i in tr])
        d_in, d_out = D["dip_in"][tr], D["dip_out"][tr]
        med = float(np.median(ytr))
        v = []
        for ia, ib in zip(D["a"][in_te], D["b"][in_te]):
            sa, sb = lib.nn._nearest(D["f"][ia]), lib.nn._nearest(D["f"][ib])
            cand = [x for x in (d_out[sa], d_in[sb]) if np.isfinite(x)]
            v.append(np.mean(cand) if cand else med)
        p["via_notes"] = np.array(v)
        for k, x in p.items():
            preds.setdefault(k, []).append(x)
        order.append(np.where(in_te)[0])
    order = np.concatenate(order)
    y, tracks = D["y"][order], D["tracks"][order]
    res = {k: with_ci(y, np.concatenate(v), tracks, rng) for k, v in preds.items()}
    print(f"\n=== {inst}: {len(y)} boundaries, median real dip {np.median(y):.1f} dB, detached (>{DETACHED_DB:.0f} dB) {np.mean(y > DETACHED_DB):.0%} ===")
    print(f"  {'predictor':12s} {'r':>18s} {'MAE(dB)':>18s} {'W1(dB)':>8s} {'AUC':>6s}")
    for k, m in res.items():
        print(f"  {k:12s} {m['r']['point']:6.2f} [{m['r']['ci95'][0]:.2f},{m['r']['ci95'][1]:.2f}]  {m['mae']['point']:6.2f} [{m['mae']['ci95'][0]:.2f},{m['mae']['ci95'][1]:.2f}] {m['w1']['point']:8.2f} {m['auc']['point']:6.2f}")
    return res


def cross(src, dst, Ds, Dd, rng):
    """Train on instrument src, predict on dst. Also report errors after shifting predictions by the target instrument's median only."""
    p = fit_predict(Ds["X"], Ds["y"], Dd["X"])
    res = {}
    print(f"\n=== cross-instrument: {src} → {dst} ({len(Dd['y'])} boundaries) ===")
    print(f"  {'predictor':12s} {'r':>6s} {'MAE':>7s} {'shift MAE':>10s} {'W1':>7s} {'shift W1':>9s} {'AUC':>6s}")
    for k in ["const", "gap_only", "knn8", "gbm", "gbm_nogap"]:
        m = metrics(Dd["y"], p[k])
        shifted = p[k] + (np.median(Dd["y"]) - np.median(p[k]))
        ms = metrics(Dd["y"], shifted)
        res[k] = {**m, "mae_shifted": ms["mae"], "w1_shifted": ms["w1"]}
        print(f"  {k:12s} {m['r']:6.2f} {m['mae']:7.2f} {ms['mae']:10.2f} {m['w1']:7.2f} {ms['w1']:9.2f} {m['auc']:6.2f}")
    return res


def main():
    rng = np.random.default_rng(42)
    D = {inst: load(inst) for inst in LIB_FILE}
    out = {"within": {inst: within(inst, D[inst], rng) for inst in D}, "cross": {}}
    for s, d in [("violin", "trumpet"), ("trumpet", "violin")]:
        out["cross"][f"{s}->{d}"] = cross(s, d, D[s], D[d], rng)
    p = QUILL / "checkpoints" / "eval" / "connection_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n→ {p}")


if __name__ == "__main__":
    main()
