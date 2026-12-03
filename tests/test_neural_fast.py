"""Fast tests for the neural layer: continuous retrieval, extra dimensions, post-processing, monophonisation, L0 control-driven interface.

No training, no sound card. Cases needing a checkpoint are skipped when the file is missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neural.neural_take import (  # noqa: E402
    INSTRUMENTS,
    ConditionedNN,
    NeuralTake,
    available_instruments,
)
from neural.perform import FPS, control_from_behavior  # noqa: E402
from neural.postfx import apply_reverb, apply_tilt  # noqa: E402

HAVE_CKPT = all(s["ckpt"].exists() and s["traj"].exists() for s in INSTRUMENTS.values())
needs_ckpt = pytest.mark.skipif(not HAVE_CKPT, reason="DDSP checkpoints / trajectory banks missing")


def _synthetic_bank(n_tracks=3, notes_per_track=6, seed=0):
    """Synthetic library: features [midi, dur, prev_gap, next_gap, first, last, art], meta carries track/note_idx.
    Trajectories are designed so adjacent notes in the same track have continuous endpoints (pitch end = next note's start), and different tracks are discontinuous."""
    rng = np.random.default_rng(seed)
    feats, trajs, meta = [], [], []
    for t in range(n_tracks):
        level = 40.0 * t  # each track's own pitch offset plateau
        for i in range(notes_per_track):
            feats.append([60 + i, 0.5, 0.0 if i else 1.0, 0.0 if i < notes_per_track - 1 else 1.0,
                          1.0 if i == 0 else 0.0, 1.0 if i == notes_per_track - 1 else 0.0, 0.0])
            tr = np.zeros((4, 48), np.float32)
            tr[0] = level + rng.normal(0, 0.5, 48)  # pitch plateau (cents)
            tr[1] = 0.1 * t
            tr[2] = 0.05 * t
            tr[3] = 0.02 * t
            trajs.append(tr)
            meta.append({"track": f"trk{t}", "note_idx": i, "midi": 60 + i, "dur": 0.5, "art": 0})
    return np.array(feats, np.float32), np.stack(trajs), meta


def test_contiguity_prefers_next_note_of_same_track():
    f, tr, meta = _synthetic_bank()
    nn = ConditionedNN(f, tr, meta=meta)
    q0 = np.array([60, 0.5, 1.0, 0.0, 1.0, 0.0, 0.0], np.float32)  # phrase-start midi 60: present in all three tracks, equal distance
    nn.last_idx = None
    nn.predict(q0)
    first = nn.last_idx
    t_first = meta[first]["track"]
    q1 = np.array([61, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    # without the continuity bonus: only context distance counts, the 61s of the three tracks tie, argmin takes the earliest
    prev = nn.trajectories[first]
    nn.predict(q1, prev_traj=prev, concat_lambda=0.0, contiguity=0.0)
    # with the continuity bonus: must choose note_idx+1 of the same track
    nn.last_idx = first
    nn.predict(q1, prev_traj=prev, concat_lambda=0.0, contiguity=1.0)
    chosen = meta[nn.last_idx]
    assert chosen["track"] == t_first and chosen["note_idx"] == meta[first]["note_idx"] + 1


def test_clone_shares_arrays_but_not_memory():
    f, tr, meta = _synthetic_bank()
    nn = ConditionedNN(f, tr, meta=meta)
    nn.predict(np.array([60, 0.5, 1.0, 0.0, 1.0, 0.0, 0.0], np.float32))
    c = nn.clone()
    assert c.trajectories is nn.trajectories and c._contig_index is nn._contig_index
    assert nn.last_idx is not None and c.last_idx is None
    before = nn.last_idx
    c.predict(np.array([65, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32))
    assert c.last_idx is not None and nn.last_idx == before  # retrieval on the clone does not change the original's memory


def test_concat_lambda_reduces_boundary_cost():
    f, tr, meta = _synthetic_bank()
    nn = ConditionedNN(f, tr, meta=meta)
    # the previous note comes from trk2 (pitch plateau 80c); candidate 61 ties across three tracks; λ>0 should pick trk2, whose endpoint is closest
    prev = nn.trajectories[[i for i, m in enumerate(meta) if m["track"] == "trk2" and m["note_idx"] == 0][0]]
    q1 = np.array([61, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    nn.last_idx = None
    nn.predict(q1, prev_traj=prev, concat_lambda=2.0)
    assert meta[nn.last_idx]["track"] == "trk2"


class _StubBehavior:
    """Minimal behaviour model: predict -> fixed (4,48) trajectory, for testing the control_from_behavior interface."""

    use_art = False

    def predict(self, feat, **kw):
        tr = np.zeros((4, 48), np.float32)
        tr[0] = 10.0 * np.sin(np.linspace(0, 6 * np.pi, 48))  # 3 periods ±10c
        tr[1] = 0.0
        tr[2] = 0.3  # brightness residual (oct)
        tr[3] = -0.2  # noise residual (log10)
        return tr


def test_control_from_behavior_extra_dims_shapes():
    score = [{"midi": 60, "dur": 0.4, "art": 0}, {"midi": 62, "dur": 0.4, "art": 0}]
    f0, loud = control_from_behavior(score, _StubBehavior(), pitch_glide=False, envelope="sustain")
    f0b, loudb, br, nz = control_from_behavior(
        score, _StubBehavior(), pitch_glide=False, envelope="sustain", extra_dims=True
    )
    T = f0.shape[1]
    assert f0b.shape == f0.shape and loudb.shape == loud.shape
    assert br.shape == (T,) and nz.shape == (T,)
    assert abs(float(np.median(br)) - 0.3) < 0.05 and abs(float(np.median(nz)) + 0.2) < 0.05
    assert pytest.approx(0.8 * FPS, abs=6) == T


def _switch_frames(f0, n_notes):
    """Frames where the f0 control stream switches between the low and the high note (the boundary frame averages both and goes to the nearer one)."""
    high = 12 * np.log2(f0.numpy()[0, :, 0] / 261.63) > 3.5
    return np.where(np.diff(high.astype(int)) != 0)[0] + 1


@pytest.mark.parametrize("dur", [0.125, 0.3, 0.5])
def test_grid_lock_keeps_onsets_on_score_grid(dur):
    n = 16
    score = [{"midi": 60 + (i % 2) * 7, "dur": dur, "art": 0} for i in range(n)]
    grid = np.round(np.arange(1, n) * dur * FPS).astype(int)

    f0, loud = control_from_behavior(
        score, _StubBehavior(), pitch_glide=False, envelope="sustain", grid_lock=True
    )
    assert f0.shape[1] == loud.shape[1] == int(round(n * dur * FPS))
    assert np.abs(_switch_frames(f0, n) - grid).max() <= 1

    # default (no grid_lock): every note starts 20 ms early and the offset accumulates, the end is about (n-1)×20 ms early
    f0_legacy, _ = control_from_behavior(score, _StubBehavior(), pitch_glide=False, envelope="sustain")
    drift = grid[-1] - _switch_frames(f0_legacy, n)[-1]
    assert drift >= (n - 2) * 0.02 * FPS


def test_grid_lock_default_off_is_unchanged():
    score = [{"midi": 60, "dur": 0.4, "art": 0}, {"midi": 62, "dur": 0.4, "art": 1}]
    a = control_from_behavior(score, _StubBehavior(), pitch_glide=False, envelope="sustain")
    b = control_from_behavior(
        score, _StubBehavior(), pitch_glide=False, envelope="sustain", grid_lock=False
    )
    assert np.array_equal(a[0].numpy(), b[0].numpy())
    assert np.array_equal(a[1].numpy(), b[1].numpy())


def test_postfx_identity_at_neutral():
    y = np.random.default_rng(0).normal(size=4000)
    assert np.array_equal(apply_tilt(y, 16000, 0.5), y)
    assert np.array_equal(apply_reverb(y, 16000, 0.0), y)
    assert not np.array_equal(apply_tilt(y, 16000, 0.9), y)


def test_monophonize_keeps_highest_of_chord():
    notes = [
        {"midi": 60, "start": 0.0, "len": 0.5, "vel": 100, "art": "plain"},
        {"midi": 64, "start": 0.5, "len": 0.5, "vel": 100, "art": "plain"},
        {"midi": 55, "start": 0.5, "len": 0.5, "vel": 100, "art": "plain"},  # lower note at the same onset
        {"midi": 67, "start": 1.0, "len": 1.0, "vel": 100, "art": "plain"},
    ]
    out = NeuralTake._monophonize(notes)
    assert [n["midi"] for n in out] == [60, 64, 67]


@needs_ckpt
def test_available_instruments_are_the_paper_four():
    assert available_instruments() == ["violin", "trumpet", "guitar", "glass"]


@needs_ckpt
def test_render_l0_engine_with_behavior_library():
    """L0 capture timbre × behaviour library: goes through the same NeuralTake.render path, sr from the engine, length follows the notes."""
    from runtime.engine import Engine
    from synth.instrument import build_instrument
    from tests.helpers import make_test_snapshot

    eng = Engine(build_instrument(make_test_snapshot(), noise_level=0.02), eval_mode=True)
    nt = NeuralTake(device="cpu")
    notes = [
        {"midi": 62, "start": 0.0, "len": 0.5, "vel": 100, "art": "vibrato"},
        {"midi": 65, "start": 0.5, "len": 0.4, "vel": 100, "art": "plain"},
    ]
    y, sr = nt.render(notes, instrument=eng, behavior="violin", tail_s=0.1)
    assert sr == eng.sr
    assert abs(len(y) / sr - (0.9 + 0.1 + 0.1)) < 0.15  # notes + phrase tail 0.1 + tail
    assert np.max(np.abs(y)) > 0.5 and np.isfinite(y).all()
    with pytest.raises(ValueError):
        nt.render(notes, instrument=eng, behavior=None)  # an L0 timbre must be given a behaviour library explicitly


@needs_ckpt
def test_legato_label_shallows_the_note_change_dip():
    """The piano roll's Legato label: with legato_dip the note change into a legato note dips less than a plain one.
    Without legato_dip (eval default) the label changes nothing."""
    from analysis.connection import boundary_dips

    def phrase(art, flag=False):
        seq, t, out = [(62, 0.8), (65, 0.6), (67, 0.8), (65, 0.6), (69, 1.0)], 0.0, []
        for i, (m, d) in enumerate(seq):
            n = {"midi": m, "start": round(t, 3), "len": d, "vel": 100, "art": art if i else "pluck"}
            if flag and i:
                n["legato"] = True
            out.append(n)
            t += d
        return out

    spans = [(0.0, 0.8), (0.8, 1.4), (1.4, 2.2), (2.2, 2.8), (2.8, 3.8)]
    nt = NeuralTake(device="cpu")

    def dip(notes, **kw):
        import torch

        torch.manual_seed(0)  # the DDSP noise branch is random
        y, sr = nt.render(notes, instrument="violin", grid_lock=True, **kw)
        return float(np.nanmean(boundary_dips(np.asarray(y, np.float64), sr, spans))), y

    plain, y_plain = dip(phrase("pluck"), legato_dip=0.5)
    legato, _ = dip(phrase("legato"), legato_dip=0.5)
    flagged, _ = dip(phrase("vibrato", flag=True), legato_dip=0.5)
    assert plain - legato > 3.0 and legato < 7.0
    assert flagged < 7.0
    _, y_off = dip(phrase("legato"))  # no legato_dip: same audio as plain notes
    assert np.allclose(y_off, dip(phrase("pluck"))[1])


def test_app_timbre_checkpoint_only_with_ui_flag_and_file(tmp_path, monkeypatch):
    """The app's own violin checkpoint replaces the paper's only when ui is set and the file exists."""
    import neural.neural_take as ntk

    own = tmp_path / "own_violin.pt"
    monkeypatch.setitem(ntk.UI_TIMBRE_CKPT, "violin", own)
    paper = ntk.INSTRUMENTS["violin"]["ckpt"]
    assert ntk.timbre_ckpt("violin", ui=True) == paper  # no file yet
    own.write_bytes(b"x")
    assert ntk.timbre_ckpt("violin", ui=True) == own
    assert ntk.timbre_ckpt("violin", ui=False) == paper  # eval and the web demo
    assert ntk.timbre_ckpt("glass", ui=True) == ntk.INSTRUMENTS["glass"]["ckpt"]  # no app checkpoint for glass
    assert NeuralTake(device="cpu").ui_timbres is False


@needs_ckpt
def test_release_s_fades_the_phrase_end_and_leaves_the_rest_alone():
    """release_s: the phrase no longer stops at the note end, the release never rises above the phrase-end level,
    and the audio before the note end is the same as without it."""
    notes = [
        {"midi": 62, "start": 0.0, "len": 0.6, "vel": 100, "art": "pluck"},
        {"midi": 65, "start": 0.6, "len": 0.8, "vel": 100, "art": "pluck"},
    ]
    end, rel = 1.4, 0.15
    for inst in ("violin", "glass"):
        nt = NeuralTake(device="cpu")

        def run(nt=nt, inst=inst, **kw):
            # noise off: the noise branch draws a different sequence when the control stream gets longer
            y, sr = nt.render(notes, instrument=inst, grid_lock=True, target_lufs=-18.0, noise_gain=0.0, **kw)
            return np.asarray(y, np.float64), sr

        cut, sr = run()
        y, _ = run(release_s=rel)
        k = int(end * sr)

        def rms_db(a):
            return 20 * np.log10(np.sqrt(np.mean(a**2)) + 1e-12)

        assert rms_db(cut[k + 80 : k + 800]) < -100  # the cut render is silent 5 ms after the note end
        last = rms_db(y[k - 192 : k])
        w = int(0.016 * sr)
        tail = [rms_db(y[k + i * w : k + (i + 1) * w]) for i in range(int(rel / 0.016))]
        assert tail[1] > last - 20  # still sounding 16 to 32 ms after the note end
        assert max(tail) <= last + 1.0  # never above the phrase end
        assert tail[-1] < last - 40  # and gone by the end of the release
        # both renders are levelled to the same LUFS; the release adds too little energy to move the gain
        assert np.allclose(y[: k - 400], cut[: k - 400], rtol=0.05, atol=1e-3)


def test_drop_weak_vibrato_filters_only_the_vibrato_pool():
    """A vibrato-labeled entry without a vibrato-band oscillation leaves the vibrato pool; plain entries and short
    entries stay, and a library that would keep too few entries is left alone."""
    rng = np.random.default_rng(0)
    n = 60
    feats = np.zeros((n, 7), np.float32)
    feats[:, 0] = 60 + rng.integers(0, 12, n)
    feats[:, 1] = 1.0  # one second per note: 48 points = 48 fps
    feats[:30, 6] = 1  # the first half is labeled vibrato
    t = np.linspace(0.0, 1.0, 48)
    traj = np.zeros((n, 4, 48), np.float32)
    traj[:20, 0] = 20.0 * np.sin(2 * np.pi * 6.0 * t)  # entries 0..19: a real 6 Hz vibrato, 40 c peak to peak
    traj[20:28, 0] = 20.0 * np.sin(2 * np.pi * 1.5 * t)  # entries 20..27: slow drift, labeled vibrato all the same
    feats[28:30, 1] = 0.3  # entries 28, 29: too short to judge, flat
    nn = ConditionedNN(feats, traj)
    plain_before = nn._pools[0].copy()
    assert nn.drop_weak_vibrato(min_keep=10) == 8
    assert sorted(nn._pools[1].tolist()) == list(range(20)) + [28, 29]
    assert np.array_equal(nn._pools[0], plain_before)
    q = np.array([64.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)
    assert nn._nearest(q) in set(range(20)) | {28, 29}
    nn2 = ConditionedNN(feats, traj)
    assert nn2.drop_weak_vibrato(min_keep=40) == 0 and len(nn2._pools[1]) == 30  # too few would remain: unchanged


@needs_ckpt
def test_app_renders_glass_behavior_with_a_steady_pitch(monkeypatch):
    """Desktop app only: a vibrato label with the glass behavior is rendered as plain (a glass cannot vibrato; its
    labeled notes are mode beating). The evaluation path keeps the label."""
    import neural.perform as perform

    seen = []
    real = perform.control_from_behavior

    def spy(score, *a, **k):
        seen.append([int(s.get("art", 0)) for s in score])
        return real(score, *a, **k)

    monkeypatch.setattr(perform, "control_from_behavior", spy)
    notes = [
        {"midi": 67, "start": 0.0, "len": 1.2, "vel": 100, "art": "vibrato"},
        {"midi": 69, "start": 1.2, "len": 0.4, "vel": 100, "art": "slide"},
    ]
    for ui, beh, want in ((False, "glass", [1, 2]), (True, "glass", [0, 2]), (True, "violin", [1, 2])):
        seen.clear()
        NeuralTake(ui_timbres=ui).render(notes, instrument="glass", behavior=beh, grid_lock=True)
        assert seen == [want], (ui, beh, seen)
    seen.clear()
    NeuralTake(ui_timbres=True).render(notes, instrument="glass", behavior=None, grid_lock=True)  # own library
    assert seen == [[0, 2]]


@needs_ckpt
def test_app_violin_vibrato_pool_drops_weak_entries():
    """Desktop app only: the violin's vibrato pool loses its weakly vibrating notes; the evaluation pool is whole."""
    paper = NeuralTake(ui_timbres=False).voice("violin").nn
    app = NeuralTake(ui_timbres=True).voice("violin").nn
    assert len(app._pools[1]) < len(paper._pools[1])
    assert len(app._pools[1]) > 0.8 * len(paper._pools[1])
    assert np.array_equal(app._pools[0], paper._pools[0])
    tpt_paper = NeuralTake(ui_timbres=False).voice("trumpet").nn
    tpt_app = NeuralTake(ui_timbres=True).voice("trumpet").nn
    assert len(tpt_app._pools[1]) == len(tpt_paper._pools[1])  # too little real vibrato to filter by


def test_auto_vibrato_lets_the_library_decide_for_plain_notes():
    """With auto-vibrato on, a plain query may retrieve a clear-vibrato entry and is then processed as vibrato; a library
    without clear vibrato is left alone, and vibrato queries do not change."""
    n = 40
    feats = np.zeros((n, 7), np.float32)
    feats[:, 0] = 64
    feats[:, 2:6] = 1.0  # isolated notes, like the one-note queries below
    feats[:20, 1] = 0.25  # plain entries are short
    feats[20:, 1] = 1.2  # vibrato entries are long
    feats[20:, 6] = 1
    t = np.linspace(0.0, 1.2, 48)
    traj = np.zeros((n, 4, 48), np.float32)
    traj[20:, 0] = 20.0 * np.sin(2 * np.pi * 5.5 * t)
    nn = ConditionedNN(feats, traj)
    long_plain = [{"midi": 64, "dur": 1.2, "art": 0}]
    f0_off = control_from_behavior(long_plain, nn, envelope="sustain", grid_lock=True)[0].numpy()[0, :, 0]
    assert nn.enable_auto_vibrato() == 20 and nn.auto_vibrato
    f0_on = control_from_behavior(long_plain, nn, envelope="sustain", grid_lock=True)[0].numpy()[0, :, 0]
    cents = lambda f: 1200 * np.log2(f / (440 * 2 ** ((64 - 69) / 12)))  # noqa: E731
    mid = slice(len(f0_on) // 5, -len(f0_on) // 5)
    assert np.ptp(cents(f0_off)[mid]) < 3.0  # off: a plain note is held flat
    assert np.ptp(cents(f0_on)[mid]) > 25.0  # on: the long note came from a vibrato entry and keeps its oscillation
    short_plain = [{"midi": 64, "dur": 0.25, "art": 0}]
    control_from_behavior(short_plain, nn, envelope="sustain", grid_lock=True)
    assert not nn.picked_vibrato()  # a short note still finds a plain entry
    flat = ConditionedNN(feats, np.zeros_like(traj))
    assert flat.enable_auto_vibrato() == 0 and flat.vibrato_rare  # no clear vibrato: nothing opened ...
    control_from_behavior([{"midi": 64, "dur": 1.2, "art": 1}], flat, envelope="sustain", grid_lock=True)
    assert int(flat.art[flat.last_idx]) == 0  # ... and a vibrato query is answered from the plain entries
    unlabeled = ConditionedNN(feats[:, :6], traj)
    assert unlabeled.enable_auto_vibrato() == 0 and not unlabeled.auto_vibrato  # no labels: nothing changes


@needs_ckpt
def test_noise_lowcut_removes_the_rumble_and_nothing_else():
    """The app's low cut takes the DDSP noise branch out below the played pitch; the default call is unchanged."""
    import torch

    model = NeuralTake(ui_timbres=False).voice("glass").model
    f0 = torch.full((1, 500, 1), 440.0)
    z = torch.full((1, 500, 1), 0.2)
    with torch.no_grad():
        torch.manual_seed(0)
        a = model(f0, z, noise_gain=0.6, noise_gate_db=-1.0)
        torch.manual_seed(0)
        b = model(f0, z, noise_gain=0.6, noise_gate_db=-1.0, noise_lowcut=None)
        torch.manual_seed(0)
        c = model(f0, z, noise_gain=0.6, noise_gate_db=-1.0, noise_lowcut=1.0)
    assert torch.equal(a, b)
    g = model.noise_lowcut_gain(f0, 1.0)[0, 0].numpy()
    hz = np.linspace(0, 8000, len(g))
    assert g[hz < 220].max() == 0.0 and g[hz >= 440].min() == 1.0

    def low(y):
        y = y[0, 16000:].numpy().astype(np.float64)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        fr = np.fft.rfftfreq(len(y), 1 / 16000)
        return 10 * np.log10(spec[fr < 150].sum() / spec.sum() + 1e-15), 10 * np.log10(spec[(fr > 400) & (fr < 480)].sum() / spec.sum())

    (la, ha), (lc, hc) = low(a), low(c)
    assert lc < la - 30.0  # the rumble below 150 Hz is gone
    assert abs(hc - ha) < 0.1  # the note itself is untouched


def test_attack_s_slows_only_the_phrase_start():
    """attack_s replaces the 30 ms phrase-start rule with a longer smooth rise; None keeps the rule, and notes inside
    the phrase are not touched."""
    feats, trajs, meta = _synthetic_bank()
    nn = ConditionedNN(feats, trajs, meta=meta)
    score = [{"midi": 60, "dur": 0.8, "art": 0}, {"midi": 62, "dur": 0.8, "art": 0}]
    base = control_from_behavior(score, nn, envelope="sustain", grid_lock=True)[1].numpy()[0, :, 0]
    same = control_from_behavior(score, nn, envelope="sustain", grid_lock=True, attack_s=None)[1].numpy()[0, :, 0]
    slow = control_from_behavior(score, nn, envelope="sustain", grid_lock=True, attack_s=0.18)[1].numpy()[0, :, 0]
    assert np.array_equal(base, same)

    def frames_to(l, frac=0.9):  # frames until the first note comes within 10% (in z) of its settled level
        top = np.median(l[60:150])
        return int(np.argmax(l >= top - (1 - frac) * (top - l[0])))

    assert frames_to(base) <= int(0.03 * FPS) + 1
    assert int(0.10 * FPS) <= frames_to(slow) <= int(0.18 * FPS)
    assert np.all(np.diff(slow[: int(0.18 * FPS)]) >= -1e-6)  # one smooth rise
    n1 = int(0.8 * FPS)
    assert np.allclose(base[n1 + 10 :], slow[n1 + 10 :], atol=1e-5)  # the second note is the same


def test_vibrato_label_is_library_decided_where_real_vibrato_is_rare():
    """A library whose vibrato-labeled notes mostly do not vibrate answers a vibrato query like a plain one."""
    n = 60
    feats = np.zeros((n, 7), np.float32)
    feats[:, 0] = 64
    feats[:, 1] = 1.2
    feats[:, 2:6] = 1.0
    feats[20:, 6] = 1  # 40 labeled entries ...
    t = np.linspace(0.0, 1.2, 48)
    traj = np.zeros((n, 4, 48), np.float32)
    traj[20:57, 0] = 12.0 * np.sin(2 * np.pi * 2.0 * t)  # ... 37 of them only drift
    traj[57:, 0] = 20.0 * np.sin(2 * np.pi * 5.5 * t)  # ... 3 really vibrate
    feats[57:, 0] = 76  # and sit an octave away from the query
    nn = ConditionedNN(feats, traj)
    assert nn.enable_auto_vibrato() == 3 and nn.vibrato_rare
    cents = lambda f: 1200 * np.log2(f / (440 * 2 ** ((64 - 69) / 12)))  # noqa: E731
    f0 = control_from_behavior([{"midi": 64, "dur": 1.2, "art": 1}], nn, envelope="sustain", grid_lock=True)[0].numpy()[0, :, 0]
    assert not nn.picked_vibrato()
    assert np.ptp(cents(f0)[60:-60]) < 3.0  # held steady: the drifting labeled notes are not used
    rich = ConditionedNN(feats[20:], np.concatenate([traj[57:]] * 13 + [traj[57:58]]), slide_cap=1e9)
    assert not rich.vibrato_rare


@needs_ckpt
def test_app_trumpet_treats_vibrato_as_rare_and_violin_does_not():
    app = NeuralTake(ui_timbres=True)
    assert app.voice("trumpet").nn.vibrato_rare and app.voice("trumpet").nn.auto_vibrato
    assert app.voice("violin").nn.auto_vibrato and not app.voice("violin").nn.vibrato_rare
    assert not app.voice("glass").nn.auto_vibrato
    assert not NeuralTake(ui_timbres=False).voice("violin").nn.auto_vibrato


def test_sustain_anchor_keeps_the_held_part_in_tune():
    """A source note that starts a semitone flat and settles: with the mean anchor the held part sits sharp for the
    whole note; with the sustain anchor it is in tune. Default (paper) behavior is the mean anchor."""
    feats = np.zeros((4, 7), np.float32)
    feats[:, 0] = 64
    feats[:, 1] = 1.0
    feats[:, 2:6] = 1.0
    traj = np.zeros((4, 4, 48), np.float32)
    traj[:, 0, :12] = -100.0  # the first quarter of the source note is 100 cents flat
    nn = ConditionedNN(feats, traj)
    score = [{"midi": 64, "dur": 1.0, "art": 0}]
    nom = 440 * 2 ** ((64 - 69) / 12)
    held = lambda f: float(np.median(1200 * np.log2(f[int(0.5 * len(f)) : int(0.9 * len(f))] / nom)))  # noqa: E731
    mean_anchor = control_from_behavior(score, nn, envelope="sustain", grid_lock=True)[0].numpy()[0, :, 0]
    sus_anchor = control_from_behavior(score, nn, envelope="sustain", grid_lock=True, sustain_anchor=True)[0].numpy()[0, :, 0]
    assert held(mean_anchor) > 15.0
    assert abs(held(sus_anchor)) < 2.0


@needs_ckpt
def test_app_sounds_only_trained_harmonics_below_the_trained_range():
    """Below its trained range the glass model's untrained harmonics would carry most of the energy; the app masks
    them. In range nothing changes, and the evaluation path is as trained."""
    import torch

    from neural.neural_take import ui_harm_max

    model = NeuralTake(ui_timbres=False).voice("glass").model
    assert ui_harm_max("glass") == 20 and ui_harm_max("ddsp:mine") is None

    def high_share(midi, harm_max):
        f0 = torch.full((1, 400, 1), 440.0 * 2 ** ((midi - 69) / 12))
        with torch.no_grad():
            torch.manual_seed(0)
            y = model(f0, torch.full((1, 400, 1), 0.2), noise_gain=0.0, harm_max=harm_max)[0, 8000:].numpy().astype(np.float64)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        fr = np.fft.rfftfreq(len(y), 1 / 16000)
        return 10 * np.log10(spec[fr > 4000].sum() / spec.sum() + 1e-15)

    assert high_share(48, None) > -6.0  # as trained: the buzz is nearly as strong as the note
    assert high_share(48, 20) < -40.0
    assert abs(high_share(76, None) - high_share(76, 20)) < 0.01  # in range: the same sound


def test_straight_label_overrides_the_library_decision():
    """In auto-vibrato mode a plain note may vibrate; a note marked straight stays on the plain entries. The label
    reaches the control builder from the note table."""
    n = 40
    feats = np.zeros((n, 7), np.float32)
    feats[:, 0] = 64
    feats[:, 2:6] = 1.0
    feats[:20, 1] = 0.25
    feats[20:, 1] = 1.2
    feats[20:, 6] = 1
    t = np.linspace(0.0, 1.2, 48)
    traj = np.zeros((n, 4, 48), np.float32)
    traj[20:, 0] = 20.0 * np.sin(2 * np.pi * 5.5 * t)
    nn = ConditionedNN(feats, traj)
    nn.enable_auto_vibrato()
    control_from_behavior([{"midi": 64, "dur": 1.2, "art": 0}], nn, envelope="sustain", grid_lock=True)
    assert nn.picked_vibrato()
    f0 = control_from_behavior([{"midi": 64, "dur": 1.2, "art": 0, "straight": True}], nn, envelope="sustain", grid_lock=True)[0]
    assert int(nn.art[nn.last_idx]) == 0
    cents = 1200 * np.log2(f0.numpy()[0, :, 0] / (440 * 2 ** ((64 - 69) / 12)))
    assert np.ptp(cents[60:-60]) < 3.0
    phrases = NeuralTake._phrases([{"midi": 64, "start": 0.0, "len": 1.0, "art": "straight"}, {"midi": 65, "start": 1.0, "len": 1.0, "art": "pluck"}])
    assert [p["straight"] for p in phrases[0]] == [True, False] and [p["art"] for p in phrases[0]] == [0, 0]
