"""Desktop bridge regressions: all knobs wired to the engine, strum staggering, automatic noise floor, bake guard,
real-time behaviour mode (cases needing a checkpoint are skipped when it is missing). QuillBridge() opens no stream, so it is safe."""

import queue
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
    b.set_param("artint", 1.0)
    assert b._live_gain == pytest.approx(2.0)  # with a behavior library the knob is the trajectory strength
    b.set_param("artint", 0.0)
    assert b._live_gain == pytest.approx(0.3)
    b.set_param("artint", 0.5)
    assert pytest.approx(V._SLIDE_FEEL_BASE[0]) == V._P.slide_noise and b._live_gain == pytest.approx(1.0)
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

    # This test inspects the command sent to a mocked subprocess. It never loads weights.
    checkpoint = tmp_path / "base.pt"
    checkpoint.touch()
    monkeypatch.setitem(nt.INSTRUMENTS["glass"], "ckpt", checkpoint)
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
    stale, pending_release = timers
    stale.cancel.assert_called_once()
    # Force the race in which a cancelled callback already woke up.
    stale.fire()
    assert [n["vel"] for n in b.record_poll()["notes"] if n["midi"] == 67] == [90]
    b.note_on(67, 91, "strum")
    pending_release.cancel.assert_called_once()
    stale.fire()
    pending_release.fire()
    timers[-1].fire()
    b.note_off(67)
    assert [n["vel"] for n in b.record_stop() if n["midi"] == 67] == [90, 91]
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
        midi.queue.flush()  # the router handles events on its own thread
        events = _drain(b)
        assert events[0].kind == "vibrato"
        b.engine._apply_event(events[0])
        assert b.engine._vib_st == depth / 127
    assert [n["art"] for n in b.record_stop()] == ["vibrato", "pluck"]
    assert not midi.error_flag and not midi.queue.error_flag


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


@needs_ckpt
def test_ddsp_timbre_gets_a_live_stand_in(tmp_path, monkeypatch):
    """Picking a render-only timbre puts a harmonic-plus-noise snapshot of it into the real-time engine."""
    import ui.bridge as desktop

    monkeypatch.setattr(desktop, "USER_TONES", tmp_path)
    bridge = QuillBridge()
    assert not bridge.load_timbre_proxy("nope")["ok"]
    r = bridge.load_timbre_proxy("trumpet")
    assert r["ok"] and r["proxy"] and r["disp"] == "Trumpet" and abs(r["f0"] - 440.0) < 5.0
    cache = tmp_path / "_proxy_trumpet.npz"
    assert cache.exists()
    assert [t["name"] for t in bridge.list_tones()] == ["__default__"]  # the stand-in stays out of the tone list
    y = bridge.engine.render_offline([(0.0, "on", 69, 100, 0.0, -1), (0.6, "off", 69, 0, 0.0, -1)], 1.0)
    assert np.max(np.abs(y)) > 0.05  # the keys play it
    stamp = cache.stat().st_mtime_ns
    assert bridge.load_timbre_proxy("trumpet")["ok"] and cache.stat().st_mtime_ns == stamp  # second load: cache


def test_pitch_map_replaces_the_envelope_guess(tmp_path):
    """An instrument with a pitch map plays the sampled harmonics at each pitch, level included, survives a snapshot
    round trip and stays in step with level balancing."""
    from snapshot import load_snapshot, save_snapshot
    from synth.instrument import build_instrument

    b = QuillBridge()
    b.set_param("brightness", 0.5)  # neutral tilt (module state)
    snap = dict(load_snapshot(str(b._default_path)))
    K = np.asarray(snap["H_env"]).shape[0]
    f0s = np.array([110.0, 220.0, 440.0, 880.0])
    H = np.zeros((4, K))
    H[0, :3] = [0.2, 1.0, 0.1]  # at 110 Hz the second harmonic dominates
    H[1, :3] = [0.6, 0.6, 0.1]
    H[2, :3] = [1.0, 0.2, 0.1]
    H[3, :3] = [0.5, 0.05, 0.0]  # at 880 Hz the tone is half as strong and nearly a sine
    snap["pitch_map"] = {"f0": f0s, "H": H, "noise": np.array([4.0, 2.0, 1.0, 0.5])}
    path = save_snapshot(str(tmp_path / "pm"), snap)
    back = load_snapshot(str(path))
    assert np.allclose(back["pitch_map"]["H"], H) and np.allclose(back["pitch_map"]["f0"], f0s)
    inst = build_instrument(back, noise_level=0.0)
    ref = float(np.sqrt((np.asarray(inst.H_steady, float) ** 2).sum()))
    row = np.array([np.interp(np.log2(inst.f0_ref), np.log2(f0s), inst.pitch_map_H[:, k]) for k in range(K)])
    assert abs(np.sqrt((row**2).sum()) - ref) < 1e-6 * ref  # rows are on the H_steady scale at f0_ref
    assert abs(inst.noise_mul_at(inst.f0_ref) - 1.0) < 1e-9 and inst.noise_mul_at(110.0) > inst.noise_mul_at(880.0)
    before = inst.pitch_map_H.copy()
    g = b._ref_energy / ref
    b._balance(inst)
    assert np.allclose(inst.pitch_map_H, before * g)
    b.engine.set_instrument(inst)

    def partials(midi):
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        y = np.asarray(b.engine.render_offline([(0.0, "on", midi, 100, 0.0, -1), (1.0, "off", midi, 0, 0.0, -1)], 1.0), float)
        seg = y[int(0.4 * b.engine.sr) : int(0.9 * b.engine.sr)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        fr = np.fft.rfftfreq(len(seg), 1 / b.engine.sr)
        return [np.sqrt((spec[(fr > k * f0 * 0.97) & (fr < k * f0 * 1.03)] ** 2).sum()) for k in (1, 2)]

    lo, hi = partials(45), partials(81)  # 110 Hz and 880 Hz
    assert lo[1] > 3.0 * lo[0]  # second harmonic dominates at the bottom, as sampled
    assert hi[0] > 5.0 * hi[1]  # nearly a sine at the top


@needs_ckpt
def test_ddsp_stand_in_follows_the_model_across_pitch(tmp_path, monkeypatch):
    """The live stand-in of a DDSP timbre carries the model's harmonics at each pitch: a low key and a high key both
    show the spectrum the model's decoder gives there, and the noise level is the model's."""
    import ui.bridge as desktop

    monkeypatch.setattr(desktop, "USER_TONES", tmp_path)
    bridge = QuillBridge()
    bridge.set_param("brightness", 0.5)  # neutral tilt: the tilt is module state and other tests move it
    assert bridge.load_timbre_proxy("violin")["ok"]
    inst = bridge.engine.instrument
    assert inst.pitch_map_H is not None and inst.pitch_map_H.shape[0] == len(bridge._PROXY_MIDI)
    pm = bridge._ddsp_pitch_map("violin")
    for midi in (54, 84):  # two of the sampled pitches
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        want = pm["H"][list(bridge._PROXY_MIDI).index(midi)]
        # velocity 100 is the stand-in's neutral point (no velocity tilt), the velocity the piano roll renders at
        y = np.asarray(bridge.engine.render_offline([(0.0, "on", midi, 100, 0.0, -1), (1.2, "off", midi, 0, 0.0, -1)], 1.2), float)
        seg = y[int(0.5 * bridge.engine.sr) : int(1.1 * bridge.engine.sr)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        fr = np.fft.rfftfreq(len(seg), 1 / bridge.engine.sr)
        # band energy, not the peak bin: the engine's pitch humanization spreads the upper partials over several bins
        got = np.array([np.sqrt((spec[(fr > k * f0 * 0.97) & (fr < k * f0 * 1.03)] ** 2).sum()) for k in range(1, 7)])
        a, c = 20 * np.log10(got / got.max() + 1e-6), 20 * np.log10(want[:6] / want[:6].max() + 1e-6)
        strong = c > -20  # compare the partials that matter
        assert np.max(np.abs(a[strong] - c[strong])) < 4.0, (midi, a.round(1), c.round(1))
    h_rms = float(np.sqrt((np.asarray(inst.H_steady, float) ** 2).sum() / 2))
    t_rms = float(np.sqrt(np.mean(np.asarray(inst.noise_table, float) ** 2)))
    ratio = float(np.interp(np.log2(440.0), np.log2(pm["f0"]), pm["noise"]))
    assert abs(20 * np.log10(inst.noise_level * t_rms / h_rms) - 20 * np.log10(ratio)) < 1.0
    cached = QuillBridge()
    assert cached.load_timbre_proxy("violin")["ok"] and cached.engine.instrument.pitch_map_H is not None  # cache keeps the map


def test_live_glass_behavior_never_labels_vibrato(b):
    """With the glass behavior a live note is plain however far the vibrato knob is up; other libraries follow the knob."""
    b._live_vib = 0.8
    b._live_behavior = "glass"
    assert b._live_art_label("pluck", -1) == 0
    assert b._live_art_label("slide", 60) == 2
    b._live_behavior = "violin"
    assert b._live_art_label("pluck", -1) == 1
    b._live_behavior = None
    b._live_vib = None


def test_pending_pick_rebuild_does_not_replace_a_newly_loaded_timbre(tmp_path, monkeypatch):
    """Session restore sets the knobs, then loads the timbre. The debounced rebuild a Pick change starts must not
    land on top of the timbre loaded after it (it used to leave the default tone in the engine)."""
    import threading

    import ui.bridge as desktop
    from snapshot import load_snapshot, save_snapshot

    b = QuillBridge()
    monkeypatch.setattr(desktop, "USER_TONES", tmp_path)  # the mixins read the tone folder from ui.bridge
    snap = dict(load_snapshot(str(b._default_path)))
    snap["f0_ref"] = 330.0  # recognizably not the default tone
    save_snapshot(str(tmp_path / "mine"), snap)

    from synth import instrument as instrument_mod

    real_build = instrument_mod.build_instrument
    started, release = threading.Event(), threading.Event()

    def slow_build(s, *a, **k):  # hold the timer thread's build until the new timbre has been loaded
        if threading.current_thread() is not threading.main_thread():
            started.set()
            release.wait(5.0)
        return real_build(s, *a, **k)

    monkeypatch.setattr(instrument_mod, "build_instrument", slow_build)
    b.set_param("pick", 0.7)  # schedules the rebuild from the snapshot current at that moment (the default)
    assert started.wait(5.0)
    assert b.load_tone("mine")["ok"]
    release.set()
    b._rebuild_timer.join(5.0)
    assert abs(b.engine.instrument.f0_ref - 330.0) < 1e-6  # the loaded timbre is still the one in the engine
    b.set_param("pick", 0.3)  # a later Pick change rebuilds the loaded timbre, not the default
    release.set()
    b._rebuild_timer.join(5.0)
    assert abs(b.engine.instrument.f0_ref - 330.0) < 1e-6


@needs_ckpt
@pytest.mark.parametrize("mode", ["classic", "expressive", "expressive-after-run"])
def test_live_violin_press_vibrates_and_trumpet_and_glass_hold_steady(mode, monkeypatch):
    """A key press is queried as a note inside a phrase. With the violin behavior even a short press carries vibrato
    at every pitch; the trumpet and glass behaviors hold the pitch."""
    b = QuillBridge()
    b.set_param("vibdepth", 0.3)
    _drain(b)  # the knob also sends a vibrato event to the engine
    b.set_expressive_keys(mode != "classic")
    now = 0.0
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(perf_counter=lambda: now))

    def stats(beh):
        nonlocal now
        assert b.set_live_behavior(beh, wait=True)["ok"]
        shares, pps, loops, rows = [], [], [], set()
        for midi in range(55, 88, 4 if mode == "classic" else 1):
            b._live_dur = 0.5
            if mode == "classic":
                ctl = b._live_ctl(midi, 100, "pluck", -1)
            else:
                now += 3.0
                run = [midi - 5, midi - 3, midi - 2] if mode == "expressive-after-run" else []
                for pitch in run + [midi]:
                    assert b.note_on(pitch, 100) == "pluck"
                    event = b._q.get_nowait()
                    assert event.kind == "ctl" and len(event.value) == 7
                    now += 0.125 if pitch != midi else 1.2
                    b.note_off(pitch)
                    assert b._q.get_nowait().kind == "off"
                    now += 0.055
                ctl = event.value
                loops.append(ctl[5] is not None)
                rows.add(b._live_player.row)
            f0 = np.asarray(ctl[0])
            c = 1200 * np.log2(f0 / (440.0 * 2 ** ((midi - 69) / 12)))
            c = c[int(0.2 * len(c)) : int(0.95 * len(c))]
            x = np.linspace(-1, 1, len(c))
            r = c - np.polyval(np.polyfit(x, c, 2), x)
            spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), 4096)) ** 2
            fr = np.fft.rfftfreq(4096, 1 / 250.0)
            shares.append(spec[(fr >= 4.5) & (fr <= 7.5)].sum() / (spec[(fr >= 1) & (fr <= 12)].sum() + 1e-12))
            pps.append(np.ptp(r))
        if beh == "violin" and mode != "classic":
            assert np.mean(loops) >= 0.8
            assert len(rows) > 1
        return np.array(shares), np.array(pps)

    sh, pp = stats("violin")
    assert np.mean(sh >= 0.6) >= 0.8 and np.median(pp) >= 20.0
    sh, pp = stats("trumpet")
    assert np.mean(sh >= 0.6) <= 0.2 and np.median(pp) <= 18.0
    sh, pp = stats("glass")
    assert np.mean(sh >= 0.6) == 0.0 and np.median(pp) <= 12.0
    b.set_live_behavior(None)


def test_intensity_knob_scales_the_piano_roll_trajectories(b, monkeypatch):
    """The Intensity knob reaches piano-roll rendering as traj_gain; the stand-in's flat analysis note stays flat."""
    seen = []

    class Fake:
        ui_timbres = True

        def render(self, notes, **kw):
            seen.append(kw["traj_gain"])
            return np.zeros(160, np.float32), 16000

    monkeypatch.setattr(b, "_neural", lambda: Fake())
    note = [{"midi": 60, "start": 0.0, "len": 0.5, "vel": 100}]
    b.set_param("artint", 0.5)
    b._render_neural_once(note, "violin", {})
    b.set_param("artint", 1.0)
    b._render_neural_once(note, "violin", {})
    b._render_neural_once(note, "violin", {"traj_gain": 0.0})
    b.set_param("artint", 0.5)
    assert seen == [pytest.approx(1.0), pytest.approx(2.0), 0.0]
