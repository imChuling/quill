"""Compare nine evaluation metrics with the ISMIR 2026 demo archive.

Run python tools/reproduce_lbd.py --check-only to inspect a public checkout.
A full run requires the ten archived assets and writes to a new directory.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

QUILL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QUILL))

STORED = QUILL / "checkpoints" / "eval" / "eval_results.json"

# Pin the published result file (f865b7e), even when running from a source ZIP.
STORED_SHA256 = "1a12d1d5b717353a274435f2550d8769b5f6a87a6d5aa8f913ed32834f91c781"

CHECKPOINT_HASHES = {
    "ddsp_urmp_vn_12k.pt": "d63c58185c753f096033c3d941725acbdebd1822455297b69c2fb7516dfd9f3d",
    "ddsp_urmp_tpt_12k.pt": "ed653891fc0ed21151ef12f4495d2b9b01ef8239be08af2d667b42e3e853b831",
    "ddsp_glass.pt": "b718be519aee9e87271ad7ebbe8810b76179f55a8555d6189c02b88cc396151f",
    "ddsp_guitarset.pt": "bdc153946fec299a07943950fa0e014c5663e481e0c8d2e5fedac6f0c5fb012e",
    "behavior_distilled.pt": "238df55dadd812f4cea34dfefb9000d64d8eeaeba9855e79cabaf4cea8be1a8c",
    "vibrato_model.pt": "79b6f544502e8b8d893ae9d18ba5211cf5d866c04ce4b64934ad918304635405",
    "urmp_vn_trajectories.npz": "0f081f432874392fe8e3ca8e4558fd2be0eb6fb916e9bd04654e031a43a157fe",
    "urmp_tpt_trajectories.npz": "d80a59f5ee0c01e1394d52a5f31549d358531cc9c4b6f20a66e2d74cbc6a042c",
    "guitarset_trajectories.npz": "ac41f33d253d86bbbf6406f30cb186203b0f59bd5bb52a67631444a24283275b",
    "glass_style.npz": "198675c22031590bf2115e2324bc8bd49b4901a579ffa9505f687003be9f1bcf",
}

TOLERANCES = {
    "controllability.v0.contrast": 0.5,
    "controllability.v0.slide_ok": 0,
    "decoupling.passed": None,
    "paired_counterfactual.control_median_ratio": 1.0,
    "paired_counterfactual.control_n": 0,
    "paired_counterfactual.audio_median_ratio": 1.0,
    "processing_ablation.none.paired_median_ratio": 0.3,
    "processing_ablation.full.paired_median_ratio": 1.0,
    "glass_2x2.passed": None,
}

REQUIRED_KEYS = [
    "controllability",
    "decoupling",
    "data_curve",
    "paired_counterfactual",
    "processing_ablation",
    "glass_2x2",
]


def _get(d, dotpath):
    for k in dotpath.split("."):
        d = d[k]
    return d


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoints():
    """Hash every checkpoint that is present. Returns (no_mismatch, missing_names)."""
    ok = True
    missing = []
    ckpt = QUILL / "checkpoints"
    for name, expected in CHECKPOINT_HASHES.items():
        p = ckpt / name
        if not p.exists():
            print(f"  --    {name}  (missing from this checkout)")
            missing.append(name)
            continue
        got = _sha256(p)
        match = got == expected
        tag = " OK  " if match else " FAIL"
        print(f"  {tag}  {name}")
        if not match:
            print(f"         expected {expected}")
            print(f"         got      {got}")
            ok = False
    return ok, missing


def verify_eval_structure(stored):
    ok = True
    for key in REQUIRED_KEYS:
        if key in stored:
            print(f"   OK    eval_results.{key}")
        else:
            print(f"  MISS  eval_results.{key}")
            ok = False
    for path in TOLERANCES:
        try:
            _get(stored, path)
            print(f"   OK    {path}")
        except (KeyError, TypeError):
            print(f"  MISS  {path}")
            ok = False
    return ok


def compare(stored, fresh):
    ok = True
    for path, tol in TOLERANCES.items():
        try:
            sv = _get(stored, path)
            fv = _get(fresh, path)
        except (KeyError, TypeError):
            print(f"  MISS  {path}")
            ok = False
            continue
        # JSON booleans compare equal to 0 and 1 in Python.
        numeric = type(fv) in (int, float)
        match = sv == fv if tol is None else numeric and abs(sv - fv) <= tol
        tag = " OK  " if match else " FAIL"
        print(f"  {tag}  {path}: stored={sv}  fresh={fv}" + (f"  (tol={tol})" if tol else ""))
        if not match:
            ok = False
    return ok


def render_results():
    """Keep the historical evaluator intact and isolate each run from earlier results."""
    from tools import eval_quill

    folder = Path(tempfile.mkdtemp(prefix="lbd-", dir=QUILL / "checkpoints"))
    previous = eval_quill.OUT
    try:
        eval_quill.OUT = folder
        eval_quill.main()
    finally:
        eval_quill.OUT = previous
    return folder / STORED.name


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Compare selected metrics with the ISMIR demo archive.")
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="check the archived results and any available assets without rendering",
    )
    args = ap.parse_args()

    if not STORED.is_file() or _sha256(STORED) != STORED_SHA256:
        print(f"Archive check failed. Restore the original results file at {STORED}.")
        return 1

    stored = json.loads(STORED.read_bytes())
    hashes_ok, missing = verify_checkpoints()
    if not verify_eval_structure(stored) or not hashes_ok:
        print("Archive check failed. No evaluation was run.")
        return 1

    total = len(CHECKPOINT_HASHES)
    print(f"Stored fields checked. Verified {total - len(missing)}/{total} checkpoint hashes.")
    if args.check_only:
        if missing:
            print("Full evaluation requires the missing assets. See docs/research.md.")
        print("No audio rendered. No results reproduced.")
        return 0
    if missing:
        print(f"Cannot render without {len(missing)} missing assets. See docs/research.md.")
        return 1

    fresh_path = render_results()
    try:
        fresh = json.loads(fresh_path.read_bytes())
    except (OSError, ValueError) as exc:
        print(f"Could not read the new results at {fresh_path}: {exc}")
        return 1

    if not compare(stored, fresh):
        print("FAIL: One or more selected metrics are missing or outside tolerance.")
        return 1
    print(f"PASS: All {len(TOLERANCES)} selected metrics matched the archive within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
