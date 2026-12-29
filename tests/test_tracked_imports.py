"""Tracked code must not depend on local-only files.

Several scripts and documents are kept only on the author's machine (.git/info/exclude). A tracked file that imports
one of them works locally and breaks in a fresh clone, which is what happened to eval/latency_e2e.py.
"""

import ast
import importlib
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_latency_script_imports():
    importlib.import_module("eval.latency_e2e")


def _tracked():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    files = [f for f in out.splitlines() if f]
    return set(files) if files else None


def _module_files(mod):
    """Repo-relative candidates for a dotted module name."""
    p = Path(*mod.split("."))
    return [p.with_suffix(".py"), p / "__init__.py"]


def test_tracked_python_imports_only_tracked_local_modules():
    tracked = _tracked()
    if tracked is None:
        pytest.skip("not a git checkout")
    tracked_paths = {Path(f) for f in tracked}
    problems = []
    for rel in sorted(f for f in tracked if f.endswith(".py")):
        # the staged version, i.e. what a commit (and a clone) would contain, not the working copy
        src = subprocess.run(
            ["git", "show", f":{rel}"], cwd=ROOT, capture_output=True, text=True
        ).stdout
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        here = Path(rel).parent
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for mod in names:
                for base in (
                    Path("."),
                    here,
                ):  # repo root, and the file's own folder (scripts add it to sys.path)
                    for cand in _module_files(mod):
                        path = base / cand
                        if path not in tracked_paths and (ROOT / path).exists():
                            problems.append(f"{rel}: imports {mod} -> {path} (not tracked)")
    assert not problems, "\n".join(problems)
