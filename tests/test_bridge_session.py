"""Session persistence: roundtrip, validation, corrupt-file tolerance, atomic write."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

from bridge_session import BridgeSessionMixin, clean_session  # noqa: E402


class _B(BridgeSessionMixin):
    def __init__(self, path):
        self.SESSION_PATH = path


FULL = {
    "params": {"brightness": 0.7, "noise": 0.1, "master": 0.5, "bogus": 3},
    "adsr": {"a": 0.1, "d": 0.2, "s": 0.8, "r": 0.4},
    "poly": True,
    "live_behavior": "violin",
    "tone": "glass studio",
    "tempo": 96,
    "piano": {
        "bpm": 96,
        "notes": [
            {"midi": 62, "start": 0.0, "len": 0.5, "vel": 100, "art": "pluck"},
            {"midi": 200, "start": 0.0, "len": 0.5},  # out of range → dropped
            {"midi": 65, "start": 0.5, "len": 0.4},  # vel/art default
        ],
        "neural": "glass",
        "behavior": "violin",
        "traj_gain": 5.0,  # clamped
        "vib_source": "model",
        "vib_random": 0.4,
    },
    "junk": {"x": 1},
}


def test_roundtrip_and_validation(tmp_path):
    b = _B(tmp_path / "s.json")
    r = b.save_session(FULL)
    assert r["ok"] and Path(r["path"]).exists()
    s = b.load_session()
    assert "junk" not in s and "bogus" not in s["params"]
    assert s["params"]["brightness"] == 0.7 and s["adsr"]["s"] == 0.8 and s["poly"] is True
    assert s["live_behavior"] == "violin" and s["tone"] == "glass studio" and s["tempo"] == 96.0
    pr = s["piano"]
    assert [n["midi"] for n in pr["notes"]] == [62, 65]
    assert pr["notes"][1]["vel"] == 100 and pr["notes"][1]["art"] == "pluck"
    assert pr["traj_gain"] == 2.0 and pr["vib_source"] == "model" and pr["neural"] == "glass"


def test_missing_corrupt_and_future_version(tmp_path):
    p = tmp_path / "s.json"
    b = _B(p)
    assert b.load_session() == {}
    p.write_text("{not json", encoding="utf-8")
    assert b.load_session() == {}
    p.write_text(json.dumps({"version": 99, "params": {"master": 0.3}}), encoding="utf-8")
    assert b.load_session() == {}
    p.write_text("[]", encoding="utf-8")
    assert b.load_session() == {}


def test_clean_drops_bad_adsr_and_clamps():
    s = clean_session({"adsr": {"a": 0.1, "d": "x", "s": 0.5, "r": 0.2}, "params": {"master": 7}, "tempo": 999})
    assert "adsr" not in s and s["params"]["master"] == 1.0 and s["tempo"] == 240.0


def test_atomic_write_leaves_no_temp_files(tmp_path):
    b = _B(tmp_path / "s.json")
    for i in range(5):
        assert b.save_session({"params": {"master": i / 10}})["ok"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.json"]
    assert b.load_session()["params"]["master"] == 0.4


def test_pair_timbre_survives_roundtrip(tmp_path):
    """The timbre × behavior pair is session state: a DDSP or baked pair must come back
    as saved, not fall back to the captured tone (the page restores piano.neural from the
    same file, so dropping pair_timbre would leave the label and the roll disagreeing)."""
    b = _B(tmp_path / "s.json")
    b.save_session(dict(FULL, pair_timbre="glass"))
    assert b.load_session()["pair_timbre"] == "glass"
    assert "pair_timbre" not in clean_session(dict(FULL, pair_timbre=""))


def test_explicit_empty_behavior_and_zero_randomness_survive_disk(tmp_path):
    b = _B(tmp_path / "state.json")
    assert b.save_session({"live_behavior": "", "piano": {
        "behavior": "old", "vib_random": 0, "live_timbre": False, "snap_recording": False,
    }})["ok"]
    session = b.load_session()
    assert session["live_behavior"] == ""
    assert session["piano"]["vib_random"] == 0
    assert session["piano"]["live_timbre"] is False
    assert session["piano"]["snap_recording"] is False
    assert "live_behavior" not in clean_session({"piano": {"behavior": "legacy"}})


def test_timbre_controls_accept_only_known_fields(tmp_path):
    b = _B(tmp_path / "state.json")
    settings = {"capturedResonance": False, "toneNoise": "clean", "gestureColour": True}
    assert b.save_session({"model_options": dict(settings, other=True, phraseDetail="no")})["ok"]
    assert b.load_session()["model_options"] == settings
    assert "model_options" not in clean_session({"model_options": {"toneNoise": "bogus"}})


def test_malformed_values_do_not_prevent_other_notes_restoring(tmp_path):
    path = tmp_path / "state.json"
    b = _B(path)
    path.write_text('{"version":"bad"}')
    assert b.load_session() == {}
    for value in (None, {}, "?", float("inf"), float("nan")):
        bad = dict(midi=64, start=0, len=1, vel=value)
        good = dict(midi=70, start=1, len=.35, vel=95)
        notes = [bad, dict(good, start=value), dict(good, len=value), good]
        assert clean_session({"piano": {"notes": notes}})["piano"]["notes"] == [dict(good, art="pluck")]


def test_unreadable_session_survives_autosave(tmp_path):
    path = tmp_path / "session.json"
    bridge = _B(path)
    for content in (b"truncated{", b"[]", b"truncated{"):
        path.write_bytes(content)
        assert bridge.load_session() == {}
        assert bridge.save_session(FULL)["ok"]
    assert sorted(p.read_bytes() for p in tmp_path.glob("session.json.bad-*")) == [b"[]", b"truncated{"]
