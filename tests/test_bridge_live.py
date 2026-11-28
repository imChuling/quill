"""Desktop bridge regressions: all knobs wired to the engine, strum staggering, automatic noise floor, bake guard,
real-time behaviour mode (cases needing a checkpoint are skipped when it is missing). QuillBridge() opens no stream, so it is safe."""

import queue
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

import bridge as bridge_mod  # noqa: E402
from bridge import QuillBridge  # noqa: E402

from neural.neural_take import INSTRUMENTS  # noqa: E402

HAVE_CKPT = all(s["ckpt"].exists() and s["traj"].exists() for s in INSTRUMENTS.values())
needs_ckpt = pytest.mark.skipif(not HAVE_CKPT, reason="DDSP checkpoints / trajectory banks missing")


@pytest.fixture(scope="module")
def b():
    return QuillBridge()


def _drain(b):
    out = []
    while True:
        try:
            out.append(b._q.get_nowait())
        except queue.Empty:
            return out


# ---------- Knobs: every one must act on the engine ---------- #
def test_knobs_reach_engine(b):
    eng = b.engine
    b.set_param("master", 0.5)
    assert eng.master_gain == pytest.approx(0.7)
    b.set_param("noise", 0.3)
    assert eng.instrument.noise_level == 0.3
    b.set_param("vibrate", 0.5)
    assert eng.vib_rate_hz == pytest.approx(6.0)
    b.set_param("strum", 1.0)
    assert b._gi.strum_spread == pytest.approx(0.078)
    b.set_param("gsens", 1.0)
    assert b._gi.legato_dur == pytest.approx(0.1) and b._gi.slide_dur == pytest.approx(0.22)
    import synth.voice as V

    b.set_param("brightness", 1.0)
    assert pytest.approx(6.0) == V._P.tone_tilt
    b.set_param("artint", 0.5)
    assert pytest.approx(V._SLIDE_FEEL_BASE[0]) == V._P.slide_noise
    b.set_param("brightness", 0.5)
    _drain(b)


def test_pick_rebuilds_instrument_grain(b):
    b.params["pick"] = 0.0
    b._rebuild_instrument()
    g0 = np.asarray(b.engine.instrument.attack_grain, np.float64).copy()
    b.params["pick"] = 1.0
    b._rebuild_instrument()
    g1 = np.asarray(b.engine.instrument.attack_grain, np.float64)
    assert len(g0) == len(g1) and not np.allclose(g0, g1)
    b.params["pick"] = 0.5
    b._rebuild_instrument()


def test_strum_offsets_cluster(b):
    b.set_param("strum", 0.0)  # 8ms
    chord = [{"midi": m, "start": 1.0, "len": 0.5, "vel": 100, "art": "strum"} for m in (52, 57, 61)]
    solo = [{"midi": 60, "start": 2.0, "len": 0.5, "vel": 100, "art": "pluck"}]
    offs = b._gi.strum_offsets(sorted(chord + solo, key=lambda n: n["start"]))
    assert offs == pytest.approx([0.0, 0.008, 0.016, 0.0])
    ons = [round(e[0], 3) for e in b._take_events(chord) if e[1] == "on"]
    assert ons == [1.0, 1.008, 1.016]


def test_auto_noise_level_by_centroid():
    sine = np.zeros(60)
    sine[0] = 1.0
    assert QuillBridge._auto_noise_level(sine) == pytest.approx(0.30)
    rich = np.exp(-np.arange(60) * 0.15)
    assert QuillBridge._auto_noise_level(rich) == pytest.approx(0.02)


def test_bake_guards(b, tmp_path, monkeypatch):
    monkeypatch.setattr(bridge_mod, "USER_TONES", tmp_path)
    import ui.bridge as _ub
    monkeypatch.setattr(_ub, "USER_TONES", tmp_path)
    r = b.bake_ddsp("x")
    assert not r["ok"] and "Capture" in r["msg"]
    assert b.bake_status()["state"] == "idle"
    assert b.behavior_status()["state"] == "idle"
    assert b._bake_auto_base() in ("violin", "trumpet", "guitar", "glass")


def test_bake_launches_from_repo_and_uses_configured_output(tmp_path, monkeypatch):
    import json
    import subprocess
    from unittest.mock import Mock

    import soundfile as sf

    import neural.neural_take as nt
    import ui.bridge as desktop
    from ui.bridge_capture import _publish_take

    out = tmp_path / "baked tones"
    monkeypatch.setattr(desktop, "USER_TONES", tmp_path)
    monkeypatch.setattr(nt, "USER_DDSP_DIR", out)
    latest = tmp_path / "_last_take_raw.wav"
    _publish_take(latest, np.zeros(8 * 16000), 16000)
    original = latest.read_bytes()
    inspect_wav = sf.info

    def capture_during_validation(source):
        info = inspect_wav(source)
        _publish_take(latest, np.full(9 * 16000, 0.25), 16000)
        return info

    monkeypatch.setattr(sf, "info", capture_during_validation)
    launch = Mock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(subprocess, "Popen", launch)
    bridge = QuillBridge()
    first = bridge.bake_ddsp("test glass", "glass", steps=1)
    assert first["ok"] and first["take_s"] == 8.0
    args = launch.call_args.args[0]
    assert launch.call_args.kwargs["cwd"] == ROOT
    assert args[args.index("-m") + 1] == "neural.bake_ddsp"
    assert Path(args[args.index("--out") + 1]) == out
    snapshot = Path(args[args.index("--wav") + 1])
    assert latest.read_bytes() != original
    assert snapshot.parent == Path(args[args.index("--status") + 1]).parent
    assert snapshot.read_bytes() == original
    assert not bridge.bake_ddsp("second", "glass")["ok"]
    launch.assert_called_once()

    # A failure to spawn the next worker must preserve the last job's result and log.
    first_status = Path(args[args.index("--status") + 1])
    first_status.write_text(json.dumps({"state": "done", "name": "test glass"}))
    first_log = Path(launch.call_args.kwargs["stdout"].name)
    first_log.write_text("completed first bake")
    launch.return_value.poll.return_value = 0
    previous = bridge.bake_status()
    assert previous["state"] == "done"
    launch.side_effect = OSError("launch denied")
    assert not bridge.bake_ddsp("second", "glass")["ok"]
    assert bridge.bake_status() == previous
    assert first_log.read_text() == "completed first bake"
    launch.side_effect = None
    launch.return_value = Mock()
    launch.return_value.poll.return_value = None
    assert bridge.bake_ddsp("retry", "glass")["ok"]
    assert bridge.bake_status()["state"] == "preparing"
    assert bridge._bake["status"] != first_status


# ---------- Real-time behaviour mode ---------- #
def test_released_strum_callback_cannot_start_a_note_or_steal_its_repress(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    b = QuillBridge()
    b.set_param("strum", 1.0)
    _drain(b)
    timers = []

    def timer(_delay, fire):
        t = Mock(fire=fire)
        timers.append(t)
        return t

    monkeypatch.setattr(bridge_mod.threading, "Timer", timer)
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    b.record_start()
    for m in [60, 64, 67]:
        b.note_on(m, 90)
    for m in [60, 64, 67]:
        b.note_off(m)
    stale, = timers
    stale.cancel.assert_called_once()
    # Force the race in which a cancelled callback already woke up.
    stale.fire()
    assert all(n["midi"] != 67 for n in b.record_poll()["notes"])
    b.note_on(67, 91, "strum")
    stale.fire()
    timers[-1].fire()
    b.note_off(67)
    assert [n["vel"] for n in b.record_stop() if n["midi"] == 67] == [91]
    events = [(i * 0.05, *ev) for i, ev in enumerate(_drain(b))]
    audio = b.engine.render_offline(events, 2.0)
    assert np.max(np.abs(audio[-b.engine.sr // 10:])) < 1e-6
    assert not any(v.active for v in b.engine.pool)


def test_external_cc1_updates_engine_and_recorded_behavior(monkeypatch):
    from mido import Message

    from runtime.midi_in import MidiInput

    b = QuillBridge()
    b._live_behavior, b._live_ready, b._live_on_t, b._live_dur = "violin", True, {}, 0.8
    monkeypatch.setattr(b, "_live_ctl", lambda *args, **kwargs: (np.ones(8), np.ones(8), 250.0))
    midi = MidiInput()
    midi.queue = bridge_mod._MidiRouter(b)
    b.record_start()
    for depth, pitch in [(127, 60), (0, 62)]:
        midi._on_message(Message("control_change", control=1, value=depth))
        midi._on_message(Message("note_on", note=pitch, velocity=90))
        midi._on_message(Message("note_off", note=pitch))
        events = _drain(b)
        assert events[0].kind == "vibrato"
        b.engine._apply_event(events[0])
        assert b.engine._vib_st == depth / 127
    assert [n["art"] for n in b.record_stop()] == ["vibrato", "pluck"]
    assert not midi.error_flag


@needs_ckpt
def test_live_behavior_control_stream(b):
    r = b.set_live_behavior("nope", wait=True)
    assert not r["ok"] and b.live_behavior_status()["name"] is None
    r = b.set_live_behavior("violin", wait=True)
    assert r["ok"] and r["ready"] and b._live_behavior == "violin"
    # the real-time retrieval object is a zero-copy clone of the offline one: shared arrays, separate last_idx
    live_nn = b._live_src[0]
    offline_nn = b._neural().voice("violin").nn
    assert live_nn is not offline_nn and live_nn.trajectories is offline_nn.trajectories
    # vibrato label: latest depth of the knob or CC1 >0.15
    b.set_param("vibdepth", 0.3)
    assert b._live_art_label("pluck", -1) == 1
    b.vibrato(0.0)
    assert b._live_art_label("pluck", -1) == 0
    assert b._live_art_label("slide", 60) == 2
    b.set_param("vibdepth", 0.3)
    _drain(b)
    ctl = b._live_ctl(62, 100, "pluck", -1)
    f0, amp, fps = ctl[:3]
    assert fps == 250.0 and len(f0) == len(amp) == int(max(0.8, b._live_dur) * 250)
    assert amp.max() == pytest.approx(1.0) and amp.min() > 0.0
    nom = 440.0 * 2 ** ((62 - 69) / 12)
    if len(ctl) == 3:  # fallback hands a centred final frame to the engine LFO
        assert abs(1200 * np.log2(f0[-1] / nom)) < 1.0
    assert np.abs(1200 * np.log2(f0 / nom)).max() < 60.0
    f0s, amps, _ = b._live_ctl(64, 100, "legato", 62)[:3]
    assert len(f0s) == len(f0)
    b.set_live_behavior(None)


@needs_ckpt
def test_live_behavior_event_kinds(b):
    b.set_live_behavior("violin", wait=True)
    b._held, b._onsets = [], []
    _drain(b)
    assert b.note_on(62, 100, "auto") == "pluck"
    kinds = [e.kind for e in _drain(b)]
    assert kinds == ["ctl"]
    time.sleep(0.1)  # stay clear of the strum window
    assert b.note_on(64, 100, "auto") == "legato"
    ev = _drain(b)
    assert [e.kind for e in ev] == ["ctl_legato"] and ev[0].note2 == 62
    b.note_off(62)
    b.note_off(64)
    _drain(b)
    b.set_live_behavior(None)
    b._held, b._onsets = [], []
    assert b.note_on(60, 100, "auto") == "pluck"
    assert [e.kind for e in _drain(b)] == ["on"]
    b.note_off(60)
    _drain(b)


@needs_ckpt
def test_live_phrase_renders_without_bursts(b):
    """Offline reproduction of the same event stream: no high-frequency bursts at note changes or key release (both were past regressions)."""
    b.set_live_behavior("violin", wait=True)
    b._held, b._onsets = [], []
    _drain(b)
    evs = [(0.0, "vibrato", -1, 0, 0.3, -1)]

    def on(m, t):
        time.sleep(0.1)
        b.note_on(m, 100, "auto")
        for ev in _drain(b):
            evs.append((t, ev.kind, ev.note, ev.vel, ev.value, ev.note2))

    def off(m, t):
        b.note_off(m)
        for ev in _drain(b):
            evs.append((t, ev.kind, ev.note, ev.vel, ev.value, ev.note2))

    on(62, 0.0)
    on(64, 1.0)
    off(62, 1.01)
    off(64, 1.6)
    y = np.asarray(b.engine.render_offline(evs, 2.0), np.float64)
    sr = b.engine.sr
    n = int(0.005 * sr)
    hr = []
    for s in range(int(0.2 * sr), int(1.9 * sr) - n, n):
        seg = y[s : s + n] * np.hanning(n)
        S = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(n, 1 / sr)
        if S.sum() > 1e-6 * (y**2).max() * n:
            hr.append(S[f > 4000].sum() / S.sum())
    hr = np.array(hr)
    assert hr.max() / np.median(hr) < 6.0
    assert np.sqrt(np.mean(y[int(1.9 * sr) :] ** 2)) < 1e-3  # true silence once release finishes
    b.set_live_behavior(None)
    b._held, b._onsets = [], []


@needs_ckpt
def test_rapid_behavior_switch_no_crash(b):
    """Stress test: switch behaviour libraries 20 times in a row during warm-up, without crashing or hanging."""
    for i in range(20):
        name = "violin" if i % 2 == 0 else "trumpet"
        b.set_live_behavior(name, wait=False)
    b.set_live_behavior("violin", wait=True)
    assert b.live_behavior_status()["ready"]
    b.set_live_behavior(None)


def test_live_hold_continues_measured_cycle_across_handoff():
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

    from neural.neural_take import ConditionedNN
    from runtime.engine import Event

    b = QuillBridge()
    t = np.linspace(0, 1, 48)
    tr = np.zeros((1, 4, 48), np.float32)
    tr[0, 0] = 22 * np.sin(2 * np.pi * 6 * t)
    b._live_src = (ConditionedNN([[69, 1, 1, 1, 1, 1, 1]], tr), "sustain")
    b._live_behavior, b._live_ready, b._live_on_t, b._live_dur = "test", True, {}, 0.88
    b.engine.vib_rate_hz = 2
    b.vibrato(0.6)
    b.note_on(69, 100, "pluck")
    attack = _drain(b)
    for ev in attack:
        b.engine._apply_event(ev)
    v = b.engine._note2voice[69]
    end = (len(v._ctl_f0) - 1) / v._ctl_fps

    def pitch_curve():
        return np.array([1200 * np.log2(v._ctl_at(round(s * v.sr))[0] / 440)
                         for s in np.arange(end - 0.45, end + 0.46, 0.004)])

    cents = pitch_curve()
    peaks, _ = find_peaks(cents, prominence=8)
    rates = 250 / np.diff(peaks)
    assert len(rates) >= 3 and np.all(abs(rates - 6) < 0.8)
    assert np.max(np.abs(np.diff(cents))) < 5
    assert 0.85 < np.std(cents[-100:]) / np.std(cents[:100]) < 1.15
    b.engine._apply_event(Event("vibrato", -1, 0, 0, -1))
    assert np.max(abs(pitch_curve()[-90:])) < 0.01
    b.note_off(69)
    for ev in _drain(b):
        b.engine._apply_event(ev)
    assert 69 not in b.engine._note2voice


    # Verify the rendered waveform as well: a second engine LFO on top of the
    # retrieved stream would escape assertions on _ctl_at alone.
    sr = b.engine.sr
    audio = b.engine.render_offline([(0, *ev) for ev in attack] + [(2.3, "off", 69)], 2.9)
    fundamental = sosfiltfilt(butter(3, [330, 560], fs=sr, btype="bandpass", output="sos"), audio)
    hz = gaussian_filter1d(np.gradient(np.unwrap(np.angle(hilbert(fundamental)))) * sr / (2 * np.pi), sr * 0.004)
    for lo, hi in [(0.20, end), (end + 0.1, 2.2)]:
        peaks, _ = find_peaks(hz[round(lo * sr):round(hi * sr)], prominence=1.5)
        assert len(peaks) >= 3 and abs(sr / np.median(np.diff(peaks)) - 6) < 0.6
