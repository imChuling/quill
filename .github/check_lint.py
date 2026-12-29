"""Report new Ruff findings without reformatting the archived desktop implementation."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("ruff-baseline.txt")


def findings():
    result = subprocess.run(
        ["ruff", "check", ".", "--output-format=json", "--no-cache"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode not in (0, 1):
        raise SystemExit(result.returncode)
    for item in json.loads(result.stdout):
        path = Path(item["filename"])
        start, stop = item["location"]["row"], item["end_location"]["row"]
        lines = path.read_text(encoding="utf-8").splitlines()[start - 1 : stop]
        stamp = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
        key = f'{path.relative_to(ROOT).as_posix()} {item["code"]} {stamp}'
        yield key, f'{path.relative_to(ROOT)}:{start} {item["code"]} {item["message"]}'


if __name__ == "__main__":
    known = Counter(BASELINE.read_text().splitlines())
    errors = 0
    remaining = 0
    for key, message in findings():
        if known[key]:
            known[key] -= 1
            remaining += 1
        else:
            print(message)
            errors += 1
    print(f"{remaining} existing findings, {errors} new")
    raise SystemExit(bool(errors))
