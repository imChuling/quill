"""Timbre data-efficiency curve: training audio duration → resynthesis error on a held-out test set.

Two instruments × nested duration subsets × two arms (fine-tune from the violin base / random init) × 3 seeds,
plus two untrained reference lines (the base without fine-tuning = floor; the existing full-data weights = in-sample reference).

  guitar  GuitarSet player 00 solo mic; 4 fixed tracks held out for testing, the rest concatenated into the training pool
  glass   glass_perf_studio.wav; last 15 s for testing, the rest for training

Settings match desktop baking (neural/bake_ddsp.py): 3 s chunks with 1.5 s hop, loudness standardized over the whole
training audio used, batch 6, crop 1 s. Features are cached per file (PESTO runs once).

All outputs go to --out (default checkpoints/eval/data_efficiency; QUILL_DATA_EFF_OUT can point it to an external drive). Each finished run appends one line to results.jsonl, so an interrupted run resumes.

  python tools/eval_data_efficiency.py --smoke
  python tools/eval_data_efficiency.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

QUILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUILL))

from analysis.harmonic import track_f0  # noqa: E402
from analysis.io import load  # noqa: E402
from neural.ddsp import DDSP, HOP, SR, extract_features, multiscale_spectral_loss  # noqa: E402
from neural.train_ddsp import _trim_silence, train  # noqa: E402

FPS = SR // HOP
OUT = Path(os.environ.get("QUILL_DATA_EFF_OUT", QUILL / "checkpoints" / "eval" / "data_efficiency"))
GUITARSET = Path.home() / "Desktop/MT/datasets/GuitarSet_mic"
GLASS_WAV = QUILL / "assets/glass/glass_perf_studio.wav"
BASE_CKPT = QUILL / "checkpoints/ddsp_urmp_vn_12k.pt"
FULL_CKPT = {"guitar": QUILL / "checkpoints/ddsp_guitarset.pt", "glass": QUILL / "checkpoints/ddsp_glass.pt"}

# guitar test set: one track for each of four styles, never used for training
GUITAR_TEST = ["00_BN2-131-B", "00_Funk2-108-Eb", "00_Jazz2-110-Bb", "00_SS2-107-Ab"]
GLASS_TEST_S = 15.0
DURS = {"guitar": [10, 20, 40, 80, 160, 320], "glass": [10, 20, 40, 65]}
SEEDS = [0, 1, 2]
ARMS = {  # the arms differ only in init and learning rate
    "finetune": {"lr": 3e-4, "init": True},
    "scratch": {"lr": 1e-3, "init": False},
}
STEPS, BATCH, CROP_S = 1500, 6, 1.0
CHUNK_S, CHUNK_HOP_S = 3.0, 1.5  # same as bake_ddsp.chunk_dataset
SEG_S = 3.0  # test set segment length
F0_EVAL_S = 30.0  # f0 re-extraction uses only the first 30 s of the test set (PESTO is slow)
EVAL_SEED = 1234


def _need_out(out: Path):
    """Stop if the drive under /Volumes is not mounted, since the directory cannot be created; rerunning resumes."""
    if str(out).startswith("/Volumes/") and not Path(*out.parts[:3]).is_mount():
        raise SystemExit(f"drive not mounted: {out}")
    out.mkdir(parents=True, exist_ok=True)


def _raw_loud(au):
    """Per-frame log mean square, same formula as extract_features (not standardized)."""
    au = torch.as_tensor(au, dtype=torch.float32)
    T = len(au) // HOP
    return (au[: T * HOP].reshape(T, HOP) ** 2).mean(1).clamp_min(1e-7).log()


def _z_loud(au):
    lo = _raw_loud(au)
    return (lo - lo.mean()) / (lo.std() + 1e-5)


def cached_features(wav: Path, out: Path):
    """Whole file → (f0[T], audio[T*HOP]) at 16 kHz; f0 from extract_features (PESTO), cached on disk."""
    cache = out / "feat" / f"{wav.stem}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["f0"], d["au"]
    y, sr = load(str(wav), sr=44100, max_seconds=120.0)
    y = _trim_silence(y, sr)
    f0, _, au = extract_features(y, sr)
    f0, au = f0[0, :, 0].numpy(), au[0].numpy()
    _need_out(cache.parent)
    np.savez(cache, f0=f0, au=au)
    return f0, au


def load_pools(inst: str, out: Path):
    """→ (training pool, test set), each (f0[T], audio[T*HOP])."""
    if inst == "guitar":
        files = sorted(GUITARSET.glob("00_*_solo_mic.wav"))
        test = [f for f in files if f.stem.replace("_solo_mic", "") in GUITAR_TEST]
        tr = [f for f in files if f not in test]
        cat = lambda fs: tuple(np.concatenate(x) for x in zip(*[cached_features(f, out) for f in fs]))
        return cat(tr), cat(test)
    f0, au = cached_features(GLASS_WAV, out)
    cut = len(f0) - int(GLASS_TEST_S * FPS)
    return (f0[:cut], au[: cut * HOP]), (f0[cut:], au[cut * HOP :])


def subset(pool, dur_s: float, seed: int):
    """Nested subset: circularly shift the pool by seed, then take the first dur_s seconds (a shorter subset is always a prefix of a longer one)."""
    f0, au = pool
    T = len(f0)
    off = (seed * T) // len(SEEDS)
    f0, au = np.roll(f0, -off), np.roll(au, -off * HOP)
    n = min(int(dur_s * FPS), T)
    return f0[:n], au[: n * HOP]


def chunks(f0, au):
    """Overlapping chunks in the train() data format; loudness standardized over this whole training audio (as in baking)."""
    lo = _z_loud(au)
    f0, au = torch.tensor(f0), torch.tensor(au)
    T = len(f0)
    n, h = int(CHUNK_S * FPS), int(CHUNK_HOP_S * FPS)
    out = []
    for s in range(0, max(1, T - n // 2), h):
        e = min(T, s + n)
        out.append((f0[None, s:e, None], lo[None, s:e, None], au[None, s * HOP : e * HOP]))
    return out


def evaluate(model, test):
    """Resynthesize the test set → MSS / f0 error (cents) / loudness L1. CPU and a fixed seed (the noise branch is random)."""
    f0, au = test
    lo = _z_loud(au).numpy()
    model = model.to("cpu").eval()
    n = int(SEG_S * FPS)
    mss, lerr, ys = [], [], []
    torch.manual_seed(EVAL_SEED)
    with torch.no_grad():
        for s in range(0, len(f0) - n + 1, n):
            tgt = torch.tensor(au[s * HOP : (s + n) * HOP])[None]
            y = model(torch.tensor(f0[s : s + n])[None, :, None], torch.tensor(lo[s : s + n])[None, :, None])
            mss.append(float(multiscale_spectral_loss(y, tgt)))
            lerr.append(float((_raw_loud(y[0]) - _raw_loud(tgt[0])).abs().mean()))
            ys.append(y[0].numpy())
    k = max(1, int(F0_EVAL_S / SEG_S))
    f0_out, _, t = track_f0(np.concatenate(ys[:k]), sr=SR, cross_check=False)
    f0_in = f0[np.clip((t * FPS).astype(int), 0, len(f0) - 1)]
    m = (f0_in > 50) & np.isfinite(f0_out) & (f0_out > 0)
    cents = 1200 * np.abs(np.log2(f0_out[m] / f0_in[m]))
    return {
        "mss": round(float(np.mean(mss)), 4),
        # PESTO output is quantized to pitch bins, so the median is often 0 on steady long notes; p90 separates conditions better
        "f0_cents": round(float(np.median(cents)), 2) if m.any() else None,
        "f0_cents_p90": round(float(np.percentile(cents, 90)), 2) if m.any() else None,
        "f0_frames": int(m.sum()),
        "loud_l1": round(float(np.mean(lerr)), 4),
        "test_s": round(len(mss) * SEG_S, 1),
    }


def load_model(ckpt: Path):
    m = DDSP(dropout=0.0)
    m.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True))
    return m


def done_keys(path: Path):
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["inst"], r["dur"], r["arm"], r["seed"]) for r in rows}


def append(path: Path, rec: dict):
    _need_out(path.parent)
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("  →", json.dumps(rec, ensure_ascii=False), flush=True)


def run_one(inst, dur, arm, seed, pool, test, out: Path, steps=STEPS):
    f0, au = subset(pool, dur, seed)
    data = chunks(f0, au)
    cfg = ARMS[arm]
    init = torch.load(str(BASE_CKPT), map_location="cpu", weights_only=True) if cfg["init"] else None
    ckpt = out / "ckpt" / f"{inst}_{dur}s_{arm}_s{seed}.pt"
    _need_out(ckpt.parent)
    torch.manual_seed(seed)  # random init and dropout; the crop rng inside train() is fixed to 0
    t0 = time.time()
    model, losses, best_val, _ = train(
        data, steps=steps, batch=BATCH, lr=cfg["lr"], crop_s=CROP_S, init_state=init, verbose=True
    )
    train_s = time.time() - t0
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    rec = {
        "inst": inst,
        "dur": dur,
        "arm": arm,
        "seed": seed,
        "actual_s": round(len(f0) / FPS, 1),
        "chunks": len(data),
        "steps": steps,
        "best_val": None if best_val == float("inf") else round(float(best_val), 4),
        "train_loss": round(float(np.mean(losses[-100:])), 4),
        "train_s": round(train_s, 1),
    }
    rec.update(evaluate(model, test))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--inst", default="all", choices=["all", "guitar", "glass"])
    ap.add_argument("--smoke", action="store_true", help="one run of 50 steps, writes results_smoke.jsonl")
    args = ap.parse_args(argv)
    _need_out(args.out)
    # glass first: its feature extraction is short, so training starts at once; features for the 30 guitar files are extracted when needed
    insts = ["glass", "guitar"] if args.inst == "all" else [args.inst]
    res = args.out / "results.jsonl"
    done = done_keys(res)
    pools = {}

    def pool(inst, refs=True):
        """Load features the first time an instrument is used, and evaluate the two reference lines."""
        if inst not in pools:
            pools[inst] = tr, te = load_pools(inst, args.out)
            print(f"{inst}: training pool {len(tr[0]) / FPS:.1f} s, test set {len(te[0]) / FPS:.1f} s", flush=True)
            for arm, ckpt, note in [
                ("ref_violin_base", BASE_CKPT, "floor: violin base, not fine-tuned"),
                ("ref_full_in_sample", FULL_CKPT[inst], "in_sample_reference: saw the test audio during training"),
            ]:
                if refs and (inst, 0, arm, 0) not in done:
                    rec = {"inst": inst, "dur": 0, "arm": arm, "seed": 0, "note": note}
                    rec.update(evaluate(load_model(ckpt), te))
                    append(res, rec)
        return pools[inst]

    if args.smoke:
        inst = insts[0]
        rec = run_one(inst, DURS[inst][0], "finetune", 0, *pool(inst, refs=False), args.out / "smoke", steps=50)
        append(args.out / "results_smoke.jsonl", rec)
        return 0

    # seeds in the outer loop: a full curve exists once seed 0 finishes
    todo = [
        (inst, dur, arm, seed)
        for seed in SEEDS
        for inst in insts
        for dur in DURS[inst]
        for arm in ARMS
    ]
    for i, key in enumerate(todo):
        if key in done:
            continue
        print(f"\n[{i + 1}/{len(todo)}] {key}", flush=True)
        inst, dur, arm, seed = key
        append(res, run_one(inst, dur, arm, seed, *pool(inst), args.out))
    print("all done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
