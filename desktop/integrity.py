"""Hash the research working tree, including ignored model weights and user assets."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (
    "analysis",
    "synth",
    "runtime",
    "neural",
    "library.py",
    "snapshot.py",
    "quill_config.py",
    "tools",
    "eval",
    "checkpoints",
    "assets",
    "plan_d",
    "config.yaml",
)


def snapshot():
    result = {}
    for name in PROTECTED:
        root = ROOT / name
        for p in sorted(root.rglob("*") if root.is_dir() else [root]):
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store":
                digest = hashlib.sha256()
                with p.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                result[p.relative_to(ROOT).as_posix()] = digest.hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    current = snapshot()
    if args.check:
        original = json.loads(args.manifest.read_text())
        changed = sorted(
            k for k in original.keys() | current.keys() if original.get(k) != current.get(k)
        )
        if changed:
            raise SystemExit("\n".join(changed))
    else:
        with args.manifest.open("x") as f:
            json.dump(current, f, indent=2, sort_keys=True)
    print(f"{len(current)} protected files")
