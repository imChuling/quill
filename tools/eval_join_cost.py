"""Join-cost study: can a retrieval strategy reproduce the trajectories and note boundaries of held-out real performances?

Protocol: grouped cross-validation by piece (URMP) or by player (GuitarSet). Real phrases from the held-out tracks act as the "score"
(each note's 7-dim feature is used as the query as is); the library holds only the other tracks. The trajectories each strategy
selects are compared with the real trajectories of that phrase. The comparison is at the retrieval level (48-point normalized
trajectories) and excludes render-time stretching, anchoring and label handling.

Strategies:
  mean            per-label library mean trajectory (no retrieval; regression-to-the-mean reference for RMSE)
  independent     per-note nearest neighbor (default retrieval)
  independent_iv  as above, with two melodic-interval context dims (to the next note / from the previous note)
  greedy_prod     current UI default: ConditionedNN.predict(concat_lambda=1, contiguity=1)
  vit_jump        Viterbi, transition cost = λ·endpoint jump − same-phrase bonus (global version of the greedy objective)
  vit_nll         Viterbi, transition cost = λ·learned join cost (conditional Gaussian NLL of the endpoints of real adjacent notes)
  vit_nll_iv      vit_nll + interval context

Primary metrics, fixed in advance: slow_rmse_c and energy_rmse (reconstruction of the held-out real behavior), w1_pitch and w1_energy
(Wasserstein-1 distance between the boundary distribution and the real one). Fold 0 is used only to choose λ (by slow_rmse_c); the other folds are reported.

Run: python tools/eval_join_cost.py [--inst violin trumpet guitar] [--out DIR]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.model_selection import GroupKFold

QUILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUILL))

from neural.neural_take import INSTRUMENTS, SLIDE_RANGE_CAP, ConditionedNN  # noqa: E402

E = 4  # frames averaged at each endpoint (same as ConditionedNN._CONCAT_EDGE)
K = 32
MIN_PHRASE, MAX_PHRASE = 3, 16
LAM_JUMP = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
LAM_NLL = [0.01, 0.03, 0.1, 0.3, 1.0]
N_BOOT = 300


def track_of(m):
    return str(m.get("track") or m.get("track_id") or m.get("src"))


def group_of(inst, track):
    """URMP: AuSep_<n>_<inst>_<piece id>_<piece> → piece name (different ensembles of one score form one group); GuitarSet: first two characters = player."""
    return track[:2] if inst == "guitar" else track.split("_")[-1]


def drop_duplicate_tracks(f, T, meta):
    """URMP reuses the same solo recording in pieces for different ensembles, so the library contains fully duplicated tracks.

    Notes are hashed by content (trajectory + midi/dur); a track that shares more than half its notes with a kept track is dropped.
    """
    h = np.array([hashlib.md5(np.ascontiguousarray(T[i]).tobytes() + np.ascontiguousarray(f[i, :2]).tobytes()).hexdigest() for i in range(len(T))])
    tr = np.array([track_of(m) for m in meta])
    kept, dropped = {}, []
    for t in sorted(set(tr)):
        s = set(h[tr == t])
        if any(len(s & k) > 0.5 * min(len(s), len(k)) for k in kept.values()):
            dropped.append(t)
        else:
            kept[t] = s
    keep = np.where(~np.isin(tr, dropped))[0]
    return keep, dropped


def neighbors(f, meta):
    """Adjacency within a phrase: ivn[i] = interval to the next note (semitones, clipped to ±12), ivp[j] = interval from the previous note, nxt[i] = index of the next note."""
    key = {(track_of(m), int(m["note_idx"])): i for i, m in enumerate(meta)}
    n = len(meta)
    ivn, ivp, nxt = np.zeros(n, np.float32), np.zeros(n, np.float32), np.full(n, -1)
    for (tr, ni), i in key.items():
        j = key.get((tr, ni + 1))
        if j is not None and f[i, 3] <= 0.5:
            iv = float(np.clip(f[j, 0] - f[i, 0], -12, 12))
            ivn[i], ivp[j], nxt[i] = iv, iv, j
    return ivn, ivp, nxt


def edges(T):
    return T[:, 0, :E].mean(1), T[:, 0, -E:].mean(1), T[:, 1, :E].mean(1), T[:, 1, -E:].mean(1)


def join_cov(iv, gap):
    return np.array([1.0, iv, abs(iv), float(np.clip(gap, -0.3, 0.5))])


class Lib:
    """Training library of one fold, precomputed quantities and the learned join model."""

    def __init__(self, f, T, meta):
        self.nn = ConditionedNN(f, T, meta=meta)
        nn = self.nn
        self.f, self.T = nn.features, nn.trajectories
        self.ps, self.pe, self.es, self.ee = edges(self.T)
        self.ivn, self.ivp, self.nxt = neighbors(self.f, nn.meta)
        self.iv_std = np.array([self.ivn.std(), self.ivp.std()]) + 1e-8
        names = {t: i for i, t in enumerate(sorted({track_of(m) for m in nn.meta}))}
        self.trk = np.array([names[track_of(m)] for m in nn.meta])
        self.ni = np.array([int(m["note_idx"]) for m in nn.meta])
        self.mean_traj = {int(a): self.T[idx].mean(0) for a, idx in nn._pools.items()}
        # join model: linear regression of z=[A end pitch, A end energy, B start pitch, B start energy] on [1, interval, |interval|, gap], plus residual covariance
        a = np.where(self.nxt >= 0)[0]
        b = self.nxt[a]
        Z = np.stack([self.pe[a], self.ee[a], self.ps[b], self.es[b]], 1).astype(np.float64)
        C = np.stack([join_cov(self.ivn[i], self.f[j, 2]) for i, j in zip(a, b)])
        self.W = np.linalg.lstsq(C, Z, rcond=None)[0]
        R = Z - C @ self.W
        self.P = np.linalg.inv(np.cov(R, rowvar=False) + 1e-6 * np.eye(4))

    def nll(self, iv, gap, pe_a, ee_a, ps_b, es_b):
        """(Ka,Kb) join negative log-likelihood (constant term dropped); its expected value for real adjacent notes is 2."""
        m = join_cov(iv, gap) @ self.W
        U = np.stack([pe_a - m[0], ee_a - m[1]], 1)
        V = np.stack([ps_b - m[2], es_b - m[3]], 1)
        P = self.P
        qu = np.einsum("ki,ij,kj->k", U, P[:2, :2], U)
        qv = np.einsum("ki,ij,kj->k", V, P[2:, 2:], V)
        return 0.5 * (qu[:, None] + qv[None, :]) + U @ P[:2, 2:] @ V.T

    def candidates(self, feat, ivn_q, ivp_q):
        """→ (top-K indices and distances in the 6-dim context), (top-K indices and distances in the 8-dim context with intervals)."""
        pool, d6 = self.nn._pool_and_dist(feat)
        d8 = np.sqrt(
            d6**2
            + ((self.ivn[pool] - ivn_q) / self.iv_std[0]) ** 2
            + ((self.ivp[pool] - ivp_q) / self.iv_std[1]) ** 2
        )
        out = []
        for d in (d6, d8):
            k = min(K, len(pool))
            top = np.argpartition(d, k - 1)[:k] if k < len(pool) else np.arange(len(pool))
            out.append((pool[top], d[top]))
        return out


def viterbi(cands, trans):
    """cands: [(idx, target_cost)]; trans(i, a_idx, b_idx) → (Ka,Kb) transition cost. Returns the sequence of library indices."""
    cost = cands[0][1].astype(np.float64).copy()
    back = []
    for i in range(1, len(cands)):
        tot = cost[:, None] + trans(i, cands[i - 1][0], cands[i][0])
        back.append(tot.argmin(0))
        cost = tot.min(0) + cands[i][1]
    j = int(cost.argmin())
    path = [j]
    for b in reversed(back):
        j = int(b[j])
        path.append(j)
    path.reverse()
    return np.array([int(cands[i][0][j]) for i, j in enumerate(path)])


def trans_jump(lib, lam):
    """Endpoint jump + same-phrase bonus (the same objective as the greedy ConditionedNN.predict)."""

    def fn(_i, a, b):
        cc = np.abs(lib.pe[a][:, None] - lib.ps[b][None]) + np.abs(lib.ee[a][:, None] - lib.es[b][None])
        contig = (lib.trk[a][:, None] == lib.trk[b][None]) & (lib.ni[b][None] == lib.ni[a][:, None] + 1)
        return lam * cc - contig

    return fn


def trans_nll(lib, lam, iv, gap):
    def fn(i, a, b):
        return lam * lib.nll(iv[i - 1], gap[i - 1], lib.pe[a], lib.ee[a], lib.ps[b], lib.es[b])

    return fn


def slow(x, dur):
    """Moving average scaled by note duration (window ≈ 0.2 s, one 5 Hz vibrato cycle) to keep the slow contour. x (n,48)."""
    out = np.empty_like(x)
    for i, (row, d) in enumerate(zip(x, dur)):
        w = int(np.clip(round(48 * 0.2 / max(float(d), 0.05)), 3, 23)) | 1
        out[i] = np.convolve(np.pad(row, w // 2, mode="edge"), np.ones(w) / w, mode="valid")
    return out


def phrase_metrics(S, R, R_slow, dur, art, iv, gap, lib):
    """S: selected trajectories (n,4,48); R: real trajectories. Returns per-note and per-boundary metric arrays."""
    S_slow = slow(S[:, 0], dur)
    ps, pe, es, ee = edges(S)
    rps, rpe, _, _ = edges(R)
    vib_s = (S[:, 0] - S_slow).std(1)
    vib_r = (R[:, 0] - R_slow).std(1)
    lr = np.abs(np.log((vib_s + 1.0) / (vib_r + 1.0)))
    lr[art != 1] = np.nan
    nll = np.array(
        [lib.nll(iv[i], gap[i], pe[i : i + 1], ee[i : i + 1], ps[i + 1 : i + 2], es[i + 1 : i + 2])[0, 0] for i in range(len(S) - 1)]
    )
    return {
        "slow_rmse": np.sqrt(((S_slow - R_slow) ** 2).mean(1)),
        "edge_err": 0.5 * (np.abs(ps - rps) + np.abs(pe - rpe)),
        "vib_lr": lr,
        "e_rmse": np.sqrt(((S[:, 1] - R[:, 1]) ** 2).mean(1)),
        "jump": np.abs(pe[:-1] - ps[1:]),
        "dp": ps[1:] - pe[:-1],
        "de": es[1:] - ee[:-1],
        "pe_a": pe[:-1],
        "iv": iv,
        "nll": nll,
    }


def load_library(inst):
    """→ f, T, meta (outlier slides filtered, duplicate tracks dropped), folds, and deduplication info."""
    d = np.load(str(INSTRUMENTS[inst]["traj"]), allow_pickle=True)
    f, T, meta = d["features"], d["trajectories"], json.loads(str(d["meta"]))
    rng_p = T[:, 0].max(1) - T[:, 0].min(1)
    keep = np.where((f[:, 6].astype(int) != 2) | (rng_p <= SLIDE_RANGE_CAP))[0]
    f, T, meta = f[keep], T[keep], [meta[i] for i in keep]
    n_raw = len(f)
    keep, dropped = drop_duplicate_tracks(f, T, meta)
    f, T, meta = f[keep], T[keep], [meta[i] for i in keep]
    groups = np.array([group_of(inst, track_of(m)) for m in meta])
    folds = list(GroupKFold(min(5, len(set(groups)))).split(f, groups=groups))
    return f, T, meta, folds, {"n_raw": n_raw, "dropped": dropped, "n_groups": len(set(groups))}


def build_phrases(f_te, meta_te):
    """Real phrases of the held-out tracks (chained along phrase adjacency, split when too long)."""
    ivn_te, ivp_te, nxt_te = neighbors(f_te, meta_te)
    starts = np.setdiff1d(np.arange(len(f_te)), nxt_te[nxt_te >= 0])
    phrases = []
    for s in starts:
        chain = [int(s)]
        while nxt_te[chain[-1]] >= 0:
            chain.append(int(nxt_te[chain[-1]]))
        for c0 in range(0, len(chain), MAX_PHRASE):
            q = chain[c0 : c0 + MAX_PHRASE]
            if len(q) >= MIN_PHRASE:
                phrases.append(np.array(q))
    return ivn_te, ivp_te, phrases


def run_fold(inst, f, T, meta, tr_idx, te_idx):
    lib = Lib(f[tr_idx], T[tr_idx], [meta[i] for i in tr_idx])
    nn = lib.nn
    f_te, T_te = f[te_idx], T[te_idx]
    ivn_te, ivp_te, phrases = build_phrases(f_te, [meta[i] for i in te_idx])

    recs = []
    for q in phrases:
        feats, R = f_te[q], T_te[q]
        dur, art = feats[:, 1], feats[:, 6].astype(int)
        iv, gap = ivn_te[q[:-1]], feats[1:, 2]
        R_slow = slow(R[:, 0], dur)
        cand = [lib.candidates(feats[i], ivn_te[q[i]], ivp_te[q[i]]) for i in range(len(q))]
        c6, c8 = [c[0] for c in cand], [c[1] for c in cand]

        sel = {
            "independent": np.array([int(i[np.argmin(d)]) for i, d in c6]),
            "independent_iv": np.array([int(i[np.argmin(d)]) for i, d in c8]),
        }
        nn.last_idx, prev, g = None, None, []
        for i in range(len(q)):
            prev = nn.predict(feats[i], prev_traj=prev, concat_lambda=1.0, contiguity=1.0)
            g.append(nn.last_idx)
        sel["greedy_prod"] = np.array(g)
        for lam in LAM_JUMP:
            sel[f"vit_jump@{lam}"] = viterbi(c6, trans_jump(lib, lam))
        for lam in LAM_NLL:
            sel[f"vit_nll@{lam}"] = viterbi(c6, trans_nll(lib, lam, iv, gap))
            sel[f"vit_nll_iv@{lam}"] = viterbi(c8, trans_nll(lib, lam, iv, gap))

        rec = {"real": phrase_metrics(R, R, R_slow, dur, art, iv, gap, lib)}
        rec["mean"] = phrase_metrics(np.stack([lib.mean_traj[a] for a in art]), R, R_slow, dur, art, iv, gap, lib)
        for name, s in sel.items():
            m = phrase_metrics(lib.T[s], R, R_slow, dur, art, iv, gap, lib)
            m["uniq"] = np.array([len(set(s.tolist())) / len(s)])
            contig = (lib.trk[s[:-1]] == lib.trk[s[1:]]) & (lib.ni[s[1:]] == lib.ni[s[:-1]] + 1)
            m["contig"] = contig.astype(float)
            rec[name] = m
        recs.append(rec)
    return recs


def stats(recs, name):
    cat = lambda k, who=name: np.concatenate([r[who][k] for r in recs])  # noqa: E731
    iv, pe_a = cat("iv"), cat("pe_a")
    m = np.abs(iv) >= 1
    out = {
        "slow_rmse_c": float(cat("slow_rmse").mean()),
        "energy_rmse": float(cat("e_rmse").mean()),
        "edge_err_c": float(cat("edge_err").mean()),
        "vib_logratio": float(np.nanmean(cat("vib_lr"))),
        "jump_c": float(cat("jump").mean()),
        "w1_pitch": float(wasserstein_distance(cat("dp"), cat("dp", "real"))),
        "w1_energy": float(wasserstein_distance(cat("de"), cat("de", "real"))),
        "r_iv_end": float(np.corrcoef(iv[m], pe_a[m])[0, 1]) if pe_a[m].std() > 0 else 0.0,
        "pair_nll": float(cat("nll").mean()),
    }
    if "uniq" in recs[0][name]:
        out["uniq"] = float(cat("uniq").mean())
        out["contig"] = float(cat("contig").mean())
    return out


PRIMARY = ["slow_rmse_c", "energy_rmse", "w1_pitch", "w1_energy"]


def boot(recs, name, base, rng):
    """Resample phrases: 95% CI of each metric, and CI of the paired difference from base for the primary metrics."""
    vals, diffs = [], []
    for _ in range(N_BOOT):
        rs = [recs[i] for i in rng.integers(0, len(recs), len(recs))]
        s = stats(rs, name)
        vals.append(s)
        if base and name != base:
            b = stats(rs, base)
            diffs.append({k: s[k] - b[k] for k in PRIMARY})
    ci = {k: [float(np.percentile([v[k] for v in vals], p)) for p in (2.5, 97.5)] for k in vals[0]}
    dci = {k: [float(np.percentile([d[k] for d in diffs], p)) for p in (2.5, 97.5)] for k in PRIMARY} if diffs else None
    return ci, dci


def run_inst(inst, out_dir):
    f, T, meta, folds, info = load_library(inst)
    n_raw, dropped = info["n_raw"], info["dropped"]
    print(f"\n=== {inst}: {len(f)} notes ({n_raw} before deduplication, {len(dropped)} duplicate tracks dropped), {info['n_groups']} groups, {len(folds)} folds ===", flush=True)

    dev, test = [], []
    for k, (tr, te) in enumerate(folds):
        recs = run_fold(inst, f, T, meta, tr, te)
        (dev if k == 0 else test).extend(recs)
        print(f"  fold {k}: {len(recs)} phrases, {sum(len(r['real']['slow_rmse']) for r in recs)} notes", flush=True)

    # choose λ on fold 0
    chosen = {}
    for fam, lams in [("vit_jump", LAM_JUMP), ("vit_nll", LAM_NLL), ("vit_nll_iv", LAM_NLL)]:
        best = min(lams, key=lambda lam: stats(dev, f"{fam}@{lam}")["slow_rmse_c"])
        chosen[fam] = best
    methods = ["real", "mean", "independent", "independent_iv", "greedy_prod"] + [f"{k}@{v}" for k, v in chosen.items()]

    rng = np.random.default_rng(42)
    res = {"n_notes": len(f), "n_notes_before_dedupe": n_raw, "dropped_duplicate_tracks": dropped, "n_phrases_test": len(test), "n_notes_test": int(sum(len(r["real"]["slow_rmse"]) for r in test)), "chosen_lambda": chosen, "methods": {}, "sweep": {}}
    for name in methods:
        ci, dci = boot(test, name, "independent", rng)
        res["methods"][name] = {"point": stats(test, name), "ci95": ci, "diff_vs_independent_ci95": dci}
    for fam, lams in [("vit_jump", LAM_JUMP), ("vit_nll", LAM_NLL), ("vit_nll_iv", LAM_NLL)]:
        res["sweep"][fam] = {str(lam): stats(test, f"{fam}@{lam}") for lam in lams}

    cols = ["slow_rmse_c", "energy_rmse", "w1_pitch", "w1_energy", "edge_err_c", "vib_logratio", "jump_c", "r_iv_end", "pair_nll", "uniq", "contig"]
    print(f"  test set {res['n_phrases_test']} phrases / {res['n_notes_test']} notes; λ (chosen on fold 0): {chosen}")
    print("  " + f"{'method':22s}" + "".join(f"{c:>13s}" for c in cols))
    for name in methods:
        p = res["methods"][name]["point"]
        print("  " + f"{name:22s}" + "".join(f"{p[c]:13.3f}" if c in p else f"{'':>13s}" for c in cols))
    print("  paired difference from independent on primary metrics, 95% CI (negative = better):")
    for name in methods[3:]:
        dci = res["methods"][name]["diff_vs_independent_ci95"]
        print("  " + f"{name:22s}" + "  ".join(f"{k} [{dci[k][0]:+.3f}, {dci[k][1]:+.3f}]" for k in PRIMARY))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"join_cost_{inst}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", nargs="+", default=["violin", "trumpet", "guitar"])
    ap.add_argument("--out", type=Path, default=QUILL / "checkpoints" / "eval" / "join_cost")
    args = ap.parse_args()
    for inst in args.inst:
        run_inst(inst, args.out)


if __name__ == "__main__":
    main()
