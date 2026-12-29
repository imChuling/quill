"""Exercise the persistence boundary with complete scores and unsafe input."""

import json
from pathlib import Path

import pytest

from ui.bridge_session import BridgeSessionMixin


@pytest.fixture
def session(tmp_path):
    bridge = BridgeSessionMixin()
    bridge.SESSION_PATH = tmp_path / "session.json"
    return bridge


@pytest.mark.parametrize("size", [3999, 4000, 4001, 8192])
def test_last_edit_survives_close_and_reopen(session, size):
    # Editing can append an earlier note to the end of the list.
    notes = [dict(midi=60, vel=92, start=i * .125, len=.125, art="pluck") for i in range(size)]
    notes[-1] = dict(midi=78, vel=111, start=.25, len=.375, art="vibrato", legato=True)
    assert session.save_session({"piano": {"notes": notes}})["ok"]
    saved = session.load_session()
    assert saved["piano"]["notes"] == notes
    assert session.save_session(saved)["ok"]
    assert session.load_session()["piano"]["notes"] == notes


def test_existing_long_session_survives_an_unedited_close(session):
    notes = [{"midi": 74, "start": i, "len": .25} for i in range(4002)]
    session.SESSION_PATH.write_text(json.dumps({"version": 1, "piano": {"notes": notes}}))
    assert session.save_session(session.load_session())["ok"]
    assert len(session.load_session()["piano"]["notes"]) == len(notes)


@pytest.mark.parametrize("version", [99, "2", "bad", 1.5, True])
def test_unsupported_session_remains_intact(session, version):
    original = json.dumps(dict(version=version, unknown="keep")).encode()
    session.SESSION_PATH.write_bytes(original)
    assert session.load_session() == {}
    assert not session.save_session({"tempo": 99})["ok"]
    assert session.SESSION_PATH.read_bytes() == original


def test_external_replacement_is_not_clobbered(session):
    assert session.save_session({"tempo": 93})["ok"]
    session.load_session()
    other = b'{"version": 2, "music": "edits in another app"}'
    session.SESSION_PATH.write_bytes(other)
    assert not session.save_session({"tempo": 98})["ok"]
    assert session.SESSION_PATH.read_bytes() == other


def test_read_failure_pauses_autosave(session, monkeypatch):
    original = b'{"version": 1, "tempo": 108}'
    session.SESSION_PATH.write_bytes(original)
    with monkeypatch.context() as patch:
        def denied(_):
            raise PermissionError("unreadable")

        patch.setattr(Path, "read_bytes", denied)
        assert session.load_session() == {}
    assert not session.save_session({"tempo": 95})["ok"]
    assert session.SESSION_PATH.read_bytes() == original
    assert session.load_session()["tempo"] == 108
    assert session.save_session({"tempo": 95})["ok"]


def test_failed_backup_protects_damaged_file(session, monkeypatch):
    original = b'{"piano":'
    session.SESSION_PATH.write_bytes(original)
    real_open = Path.open

    def deny_backup(path, *args, **kwargs):
        if ".bad-" in path.name:
            raise PermissionError("disk full")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_backup)
    assert session.load_session() == {}
    assert not session.save_session({"tempo": 100})["ok"]
    assert session.SESSION_PATH.read_bytes() == original


def test_failed_replace_leaves_no_staged_session(session, monkeypatch):
    import os

    assert session.save_session({"tempo": 114})["ok"]

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    assert not session.save_session({"tempo": 100})["ok"]
    assert session.load_session()["tempo"] == 114
    assert not list(session.SESSION_PATH.parent.glob(".session-*.json"))


def test_partial_recovery_copy_never_authorizes_overwrite(session):
    import hashlib

    original = b'{"piano":'
    path = session.SESSION_PATH
    path.write_bytes(original)
    backup = path.with_name(path.name + ".bad-" + hashlib.sha256(original).hexdigest()[:12])
    backup.write_bytes(original[:2])
    assert session.load_session() == {}
    assert not session.save_session({"tempo": 120})["ok"]
    assert path.read_bytes() == original
    assert backup.read_bytes() == original[:2]


def test_api_explains_read_only_session_and_keeps_revision_for_retry(session):
    import threading

    from ui.app_web import Api

    api = Api.__new__(Api)
    api.bridge = session
    api._session_lock = threading.Lock()
    api._saved_revision = 0
    session.SESSION_PATH.write_text('{"version": 99}')
    assert "Unsupported" in api.load_session()["session_error"]
    assert not api.save_session({"tempo": 92}, 1)["ok"]
    assert api._saved_revision == 0
    session.SESSION_PATH.write_text('{"version": 1, "tempo": 77}')
    assert api.load_session()["tempo"] == 77
    assert api.save_session({"tempo": 92}, 1)["ok"]
    assert api.load_session()["tempo"] == 92
