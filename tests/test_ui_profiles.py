"""The Perform graphs must only read local capture data."""
import numpy as np
import pytest

from ui.profiles import preview


def test_preview_reads_only_selected_channels(tmp_path):
    path = tmp_path / "take.npz"
    tone = np.tile(np.arange(64)[:, None] ** 2, (1, 40))
    trajectories = np.zeros((4, 3, 48))
    trajectories[:, 2] = np.arange(48)
    np.savez(path, H_env=tone, trajectories=trajectories, traj_keys=["pitch","noise","energy"])
    before = path.read_bytes()
    plot = np.asarray(preview(tmp_path, "take", "tone"))
    assert plot.shape == (18, 32)
    np.testing.assert_allclose(plot[0], np.arange(32)/31, atol=0.0001)
    gestures = np.asarray(preview(tmp_path, "take", "hand"))
    assert gestures.shape == (4, 48)
    np.testing.assert_allclose(gestures[0], np.arange(48)/47, atol=0.0001)
    assert before == path.read_bytes()


@pytest.mark.parametrize("env", [np.zeros((3,4)), np.arange(5), np.empty((0,1)), [[1,np.nan]]])
def test_unavailable_preview_is_empty(tmp_path,env):
    np.savez(tmp_path / "test.npz", H_env=env)
    for kind in ["tone","hand"]:
        assert preview(tmp_path,"test",kind) == []
        assert preview(tmp_path,"missing",kind) == []


def test_outside_library(tmp_path):
    folder = tmp_path / "user_tones"
    folder.mkdir()
    file = tmp_path / "other.npz"
    np.savez(file,H_env=[[1,2],[3,4]])
    (folder / "shortcut.npz").symlink_to(file)
    assert not preview(folder,"shortcut","tone")
    assert not preview(folder,"../other","tone")


def test_paired_preview_reads_source_rows(tmp_path, monkeypatch):
    from neural import neural_take
    from ui.profiles import behavior_preview

    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path)
    file = tmp_path / "source.npz"
    x = np.arange(23 * 3 * 48).reshape(23, 3, 48)
    np.savez(file, trajectories=x, traj_keys=["energy", "noise", "pitch"])
    monkeypatch.setitem(neural_take.INSTRUMENTS, "builtin", {"traj": file})
    monkeypatch.setitem(neural_take.BEHAVIOR_ONLY, "other", {"traj": file})
    before = file.read_bytes()
    rows = behavior_preview("source")
    assert rows == behavior_preview("builtin") == behavior_preview("other")
    assert len(rows) == 18 and rows[0]["note"] == 1 and rows[-1]["note"] == 23
    for row in rows:
        i = row["note"] - 1
        assert row["energy"] == x[i, 0].tolist()
        assert row["pitch"] == x[i, 2].tolist()
    assert file.read_bytes() == before


def test_paired_preview_keeps_measured_flat_pitch_only(tmp_path, monkeypatch):
    from neural import neural_take
    from ui.profiles import behavior_preview

    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path)
    file = tmp_path / "solo.npz"
    x = np.zeros((2, 2, 3))
    x[:, 1] = [1, 0, -1]
    def save(conf):
        np.savez(file, trajectories=x, traj_keys=["pitch", "energy"], confidence=conf)
    save([[0, 1], [1, 1]])
    assert behavior_preview("solo") == [{"note": 2, "pitch": [0, 0, 0], "energy": [1, 0, -1]}]
    save([[0, 1], [0, 1]])
    assert all("pitch" not in row for row in behavior_preview("solo"))
    x[:, 1, 0] = np.nan
    save([[0, 1], [0, 1]])
    assert not behavior_preview("solo")


def test_paired_preview_invalid_or_missing(tmp_path, monkeypatch):
    from neural import neural_take
    from ui.profiles import behavior_preview

    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path)
    monkeypatch.setitem(neural_take.DISTILLED_BEHAVIORS, "model", tmp_path / "unused.pt")
    np.savez(tmp_path / "model.npz", trajectories=np.ones((2, 2, 3)), traj_keys=["pitch", "energy"])
    (tmp_path / "link.npz").symlink_to(tmp_path / "model.npz")
    (tmp_path / "broken.npz").write_bytes(b"broken")
    for name in ("model", "link", "broken", "../model", "absent", "", None, []):
        assert behavior_preview(name) == []
