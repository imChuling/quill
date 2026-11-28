"""Measure the dip at every note change in the URMP stems and save it as a side file aligned row by row with the behavior library.

The behavior library itself is left unchanged. Side npz:
  dip_in[N]   dip (dB) between this note and the previous one; NaN when they are not adjacent in a phrase (gap >0.5 s or no previous note)
  dip_out[N]  dip (dB) between this note and the next one
  track[N], note_idx[N]  match the library meta, for checking

Run: python tools/extract_connections.py --inst vn --urmp <URMP root>
Output: checkpoints/urmp_<inst>_connections.npz (derived from URMP, not distributed)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

QUILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QUILL))

from analysis.connection import boundary_dips  # noqa: E402
from tools.extract_trajectories_urmp import PHRASE_GAP, load_notes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", choices=["vn", "tpt"], required=True)
    ap.add_argument("--urmp", type=Path, required=True)
    args = ap.parse_args()

    lib = np.load(str(QUILL / "checkpoints" / f"urmp_{args.inst}_trajectories.npz"), allow_pickle=True)
    meta = json.loads(str(lib["meta"]))
    N = len(meta)
    dip_in, dip_out = np.full(N, np.nan, np.float32), np.full(N, np.nan, np.float32)
    row = {(m["track"], int(m["note_idx"])): i for i, m in enumerate(meta)}

    for track in sorted({m["track"] for m in meta}):
        wav = next(args.urmp.glob(f"*/{track}.wav"))
        notes = load_notes(wav.parent / wav.name.replace("AuSep_", "Notes_").replace(".wav", ".txt"))
        y, sr = sf.read(str(wav))
        spans = [(t, t + d) for t, d, _ in notes]
        dips = boundary_dips(y, sr, spans)
        for k, d in enumerate(dips):
            if spans[k + 1][0] - spans[k][1] > PHRASE_GAP or not np.isfinite(d):
                continue
            a, b = row.get((track, k)), row.get((track, k + 1))
            if a is not None:
                dip_out[a] = d
            if b is not None:
                dip_in[b] = d

    out = QUILL / "checkpoints" / f"urmp_{args.inst}_connections.npz"
    np.savez_compressed(
        str(out),
        dip_in=dip_in,
        dip_out=dip_out,
        track=np.array([m["track"] for m in meta]),
        note_idx=np.array([int(m["note_idx"]) for m in meta]),
    )
    d = dip_out[np.isfinite(dip_out)]
    print(f"{args.inst}: {N} notes, {len(d)} with dip_out; percentiles 10/50/90 = {np.percentile(d, [10, 50, 90]).round(1)} dB; >10 dB: {np.mean(d > 10):.0%} → {out.name}")


if __name__ == "__main__":
    main()
