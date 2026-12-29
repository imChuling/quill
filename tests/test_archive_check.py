"""Check the public archive and the full evaluation without running a decoder."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

import tools
from tools import reproduce_lbd as study


@pytest.fixture
def archive(tmp_path, monkeypatch):
    folder = tmp_path / "checkpoints"
    (folder / "eval").mkdir(parents=True)
    stored = folder / "eval" / "eval_results.json"
    stored.write_bytes(study.STORED.read_bytes())
    monkeypatch.setattr(study, "STORED", stored)
    monkeypatch.setattr(study, "QUILL", tmp_path)
    files = ("first.pt", "second.pt")
    monkeypatch.setattr(
        study, "CHECKPOINT_HASHES", {f: hashlib.sha256(b"fixture").hexdigest() for f in files}
    )
    for name in files:
        (folder / name).write_bytes(b"fixture")
    monkeypatch.setattr(sys, "argv", ["reproduce_lbd.py"])

    def unexpected_render():
        pytest.fail("The evaluator ran before the archive checks passed")

    evaluator = SimpleNamespace(OUT=stored.parent, main=unexpected_render)
    monkeypatch.setattr(tools, "eval_quill", evaluator, raising=False)
    monkeypatch.setitem(sys.modules, "tools.eval_quill", evaluator)
    return evaluator


@pytest.mark.parametrize("assets", [0, 1, 2])
def test_archive_check_is_not_a_render(archive, monkeypatch, capsys, assets):
    monkeypatch.setattr(sys, "argv", ["reproduce_lbd.py", "--check-only"])
    folder = study.QUILL / "checkpoints"
    for name in list(study.CHECKPOINT_HASHES)[assets:]:
        (folder / name).unlink()
    assert study.main() == 0
    output = capsys.readouterr().out
    assert f"{assets}/2" in output
    assert "No audio rendered" in output
    assert "PASS" not in output
    (folder / "first.pt").write_bytes(b"changed")
    assert study.main() == 1
    assert "Archive check failed" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["missing", "changed", "edited baseline"])
def test_full_run_rejects_unverified_inputs(archive, fault, capsys):
    first = study.QUILL / "checkpoints" / "first.pt"
    if fault == "missing":
        first.unlink()
    elif fault == "changed":
        first.write_bytes(b"changed")
    else:
        data = json.loads(study.STORED.read_bytes())
        data["paired_counterfactual"]["control_n"] += 1
        study.STORED.write_text(json.dumps(data))
    assert study.main() == 1
    assert "PASS" not in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["no output", "missing field", "null value", "outside tolerance"])
def test_full_run_needs_fresh_matching_results(archive, fault, capsys):
    original = study.STORED.read_bytes()

    def render():
        if fault == "no output":
            return
        data = json.loads(original)
        pair = data["paired_counterfactual"]
        if fault == "missing field":
            del pair["control_median_ratio"]
        elif fault == "null value":
            pair["control_median_ratio"] = None
        else:
            pair["control_median_ratio"] += 2
        (archive.OUT / study.STORED.name).write_text(json.dumps(data))

    archive.main = render
    assert study.main() == 1
    assert "PASS" not in capsys.readouterr().out
    assert study.STORED.read_bytes() == original


def test_full_runs_compare_against_the_same_archive(archive, capsys):
    original = study.STORED.read_bytes()
    default_folder = archive.OUT
    outputs = []

    def render():
        outputs.append(archive.OUT)
        data = json.loads(original)
        data["paired_counterfactual"]["control_median_ratio"] += 0.25
        (archive.OUT / study.STORED.name).write_text(json.dumps(data))

    archive.main = render
    for _ in range(2):
        assert study.main() == 0
        output = capsys.readouterr().out
        assert "9 selected metrics" in output
        assert "all paper numbers" not in output
        assert default_folder == archive.OUT
        assert study.STORED.read_bytes() == original
    assert outputs[0] != outputs[1]
