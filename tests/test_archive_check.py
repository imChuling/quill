"""A clean public checkout can verify records without running the study."""

import hashlib
import sys

import pytest

from tools import reproduce_lbd as study


@pytest.mark.parametrize("assets", [0, 1, 2])
def test_archive_check_is_not_a_render(tmp_path, monkeypatch, capsys, assets):
    monkeypatch.setattr(sys, "argv", ["reproduce_lbd.py", "--check-only"])
    monkeypatch.setattr(study, "QUILL", tmp_path)
    files = ["first.pt", "second.pt"]
    monkeypatch.setattr(
        study, "CHECKPOINT_HASHES", {f: hashlib.sha256(b"fixture").hexdigest() for f in files}
    )
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for name in files[:assets]:
        (folder / name).write_bytes(b"fixture")
    assert study.main() == 0
    output = capsys.readouterr().out
    assert f"{assets}/2" in output
    assert "No audio rendered" in output
    assert "PASS" not in output
    (folder / files[0]).write_bytes(b"changed")
    assert study.main() == 1
    assert "Archive check failed" in capsys.readouterr().out
