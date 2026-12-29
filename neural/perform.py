"""Articulation × neural timbre: turn a phrase score into a 250 Hz (f0, loudness) control trajectory for a DDSP timbre.

control_from_behavior is the main render path (called by neural_take): micro-dynamics come from 4×48 trajectories
retrieved from the behavior library. control_from_score / render_midi / render_strum / control_from_cooked /
render_performance build the control trajectories from hand-written rules. Eval scripts and this module's demo use them.

  python -W ignore -m neural.perform
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural.ddsp import DDSP, HOP, SR  # noqa: E402

FPS = SR / HOP  # 250 Hz frame rate


def _m2f(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def _is_new_arch(path):
    """Whether the checkpoint matches the current DDSPDecoder layout (inp.4 is the second Linear); older weights cannot be loaded."""
    if not Path(path).exists():
        return False
    try:
        w = torch.load(path, map_location="cpu").get("dec.inp.4.weight")
        return w is not None and w.dim() == 2  # Linear weights are 2D; in the old layout this is a LayerNorm (1D)
    except Exception:
        return False


def note_template(real_note_path, sr_in=44100, pre=3):
    """Extract a loudness envelope template from one clean recorded note, cropped to the main attack.

    Cropping removes any pre-trigger before the main attack, so notes built from the template have a single attack and a real decay.
    """
    from scipy.signal import find_peaks

    from analysis.io import load
    from neural.ddsp import extract_features

    y, _ = load(real_note_path, sr=sr_in)
    _, loud, _ = extract_features(y, sr_in)
    t = loud[0, :, 0].numpy()
    pks, _ = find_peaks(t, prominence=0.8, distance=20)
    if len(pks):
        t = t[max(0, int(pks[0]) - pre) :]  # crop to the main attack (one pluck)
    return t


def control_from_score(score, vib_rate=5.5, template=None):
    """score: [{midi, dur, slide?, vibrato?(cents), decay?}] -> (f0[1,T,1], loud[1,T,1], onsets).

    slide=True: slide from the previous note into this one (first 40%). vibrato=cents: sinusoidal vibrato on this note.
    Loudness: per-note pluck envelope (instant attack + exponential decay), log then standardized per note, as in training.
    """
    f0_segs, loud_segs, onsets, prev, cum = [], [], [], None, 0
    for seg in score:
        n = max(2, int(seg["dur"] * FPS))
        onsets.append((cum * HOP, not seg.get("slide")))  # (sample position, plucked attack?)
        cum += n
        f0_t = _m2f(seg["midi"])
        f0 = np.full(n, f0_t, dtype=np.float64)
        if seg.get("slide") and prev is not None:
            sl = max(2, int(n * 0.4))
            f0[:sl] = _m2f(prev) * (f0_t / _m2f(prev)) ** np.linspace(0, 1, sl)
        if seg.get("vibrato"):
            t = np.arange(n) / FPS
            u = np.clip((t - 0.11) / 0.22, 0.0, 1.0)  # vibrato bloom: 110 ms delay + 220 ms fade-in
            venv = u * u * (3.0 - 2.0 * u)  # smoothstep fade-in
            f0 = f0 * 2.0 ** (venv * seg["vibrato"] * np.sin(2 * np.pi * vib_rate * t) / 1200.0)
        if template is not None:  # recorded envelope template
            loge = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(template)), template)
        else:  # fallback: synthetic pluck envelope
            t = np.arange(n) / FPS
            env = np.exp(-t / seg.get("tau", 0.45))
            a = max(1, int(0.010 * FPS))
            env[:a] *= np.linspace(0.0, 1.0, a)
            loge = np.log(env + 1e-6)
            loge = (loge - loge.mean()) / (loge.std() + 1e-5)
        f0_segs.append(f0)
        loud_segs.append(loge)
        prev = seg["midi"]
    return (
        torch.tensor(np.concatenate(f0_segs))[None, :, None].float(),
        torch.tensor(np.concatenate(loud_segs))[None, :, None].float(),
        onsets,
    )


def apply_connection(loud, bounds, depths, release_frames=10, attack_frames=8):
    """Set the loudness dip at each note change inside a phrase to a given depth.

    loud: [T] loudness control (z units). bounds: frame index of each note change. depths: target dip at each
    note change (z units, NaN = leave unchanged). The window spans release_frames before and attack_frames after
    the change (each at most half the neighboring note). Inside it the curve becomes the line between the window
    ends minus depth × a raised-cosine notch whose minimum falls on the change. This replaces the rule-based dip.
    """
    out = np.array(loud, dtype=np.float64, copy=True)
    b = np.asarray(bounds, dtype=int)
    edges = np.concatenate([[0], b, [len(out)]])
    for k, (t, d) in enumerate(zip(b, depths)):
        if d is None or not np.isfinite(d):
            continue
        r = int(min(release_frames, (t - edges[k]) // 2))
        a = int(min(attack_frames, (edges[k + 2] - t) // 2))
        if r < 1 or a < 1:
            continue
        lo, hi = t - r, t + a
        base = np.linspace(out[lo], out[hi - 1], hi - lo)
        notch = np.concatenate(
            [
                0.5 * (1 - np.cos(np.pi * np.arange(r) / r)),
                0.5 * (1 + np.cos(np.pi * np.arange(a) / a)),
            ]
        )
        out[lo:hi] = base - float(d) * notch
    return out


def control_from_behavior(
    score,
    behavior_model,
    crossfade_ms=20.0,
    pitch_glide=True,
    envelope="pluck",
    traj_gain=1.0,
    vibrato_source="retrieval",
    vibrato_predictor=None,
    instrument_idx=0,
    randomness=0.3,
    label_processing="full",
    concat_lambda=0.0,
    contiguity=0.0,
    extra_dims=False,
    grid_lock=False,
    connection=None,
    energy_gain=0.5,
    inner_rule=True,
    preserve_vibrato_rate=False,
    attack_s=None,
    sustain_anchor=False,
):
    """score + behavior model -> (f0[1,T,1], loud[1,T,1]) control stream.

    Micro-dynamics (pitch vibrato and bends, energy envelope) come from the 4×48 trajectories the behavior model predicts.

    score: [{midi, dur, art?}]  art: 0=plain 1=vibrato 2=slide, default 0
    behavior_model: object with .predict(feat) -> (4,48); if its use_art=True,
                    feat carries a 7th articulation-label dimension (conditioned retrieval).
    pitch_glide: if True, f0 crossfades at note boundaries (a slight glide).
                 If False, f0 switches at the midpoint of the overlap and only loudness crossfades.
    envelope: "pluck" (exponential decay, plucked strings) / "sustain" (attack-hold-release, bowed strings/winds)
    traj_gain: trajectory strength (1.0 = unchanged; >1 exaggerates micro-dynamics, which makes cross-instrument transfer easier to hear)
    vibrato_source: "retrieval" (default, all pitch from retrieved trajectories) /
                    "model" (vibrato notes get pitch from the learned model; plain and slide notes unchanged)
    vibrato_predictor: VibratoPredictor instance (required when vibrato_source="model")
    instrument_idx: instrument index (0=violin 1=cello 2=guitar), passed to the vibrato model
    randomness: vibrato randomness, 0 to 1 (only with vibrato_source="model")
    label_processing: "full" (default, per-label post-processing: plain lowpass/clamp, vibrato detrend/clamp/AM) /
                      "none" (retrieved trajectories as is; for ablation) /
                      "uniform" (every note detrended and clamped to ±50 c whatever its label; for ablation)
    concat_lambda / contiguity: concatenation-cost reranking and contiguous-retrieval bonus (see ConditionedNN.predict)
    extra_dims: if True, also return two numpy trajectories bright[T] and noise[T] (the library's 3rd and 4th dims:
                log2 centroid residual, log10 flatness residual), scaled by traj_gain and crossfaded the same way.
                For decoders that accept them, such as the control-driven spectral synth.
    grid_lock: if False (default, paper behavior) the crossfade overlap of adjacent notes is taken out of the timeline,
               so each note starts 20 ms early and the offset accumulates (16 sixteenth notes end about 300 ms early).
               If True the overlap takes half from each side, note changes fall on the score grid and the
               control stream is exactly as long as the score.
    sustain_anchor: how a plain or vibrato trajectory is centered on the score pitch. False (default, paper behavior)
              subtracts the mean of the whole note. True subtracts the median of its last 60%, so the held part of
              the note is in tune and an attack scoop or a tracking jump early in the source note stays where it
              was: with the mean, such a note sits sharp or flat for its whole length (up to the 50 cent clamp).
    attack_s: phrase-start attack of the sustain envelope. None (default, paper behavior) is the bowed-string rule, a
              30 ms linear ramp. A value in seconds gives a smooth (smoothstep) rise of that length, for a source that
              speaks more slowly (the desktop app uses it for the rubbed glass).
    preserve_vibrato_rate: use recorded cycle durations for retrieved vibrato. The app enables this;
                          the default keeps the paper's evaluation protocol.
    connection: if None (default) every note change inside a phrase follows the slurred rule (a nearly fixed dip). Given a
                sequence of length N-1, value k is the target dip depth between notes k and k+1 (loudness z units,
                NaN = leave unchanged); see apply_connection. Requires grid_lock=True.
    energy_gain: weight of the library's energy trajectory (median-centered log-RMS) added to loudness. Default 0.5 (paper behavior).
    inner_rule: if True (default) the sustain envelope gives every note inside a phrase the same light attack and release
                (about a 7 dB dip), so legato and detached notes sound alike. If False no rule-based dip is added inside
                the phrase and the retrieved energy trajectories alone decide how notes connect (detached notes
                are low at both ends, legato notes are flat).
    """
    cf = max(1, int(crossfade_ms / 1000.0 * FPS))
    if grid_lock:
        _starts = np.round(np.cumsum([0.0] + [float(s["dur"]) for s in score]) * FPS).astype(int)
        _base = [max(4, int(_starts[k + 1] - _starts[k])) for k in range(len(score))]
        # _ov[k] = overlap frames between notes k-1 and k (_ov[0] = _ov[N] = 0)
        _ov = [0] + [min(cf, _base[k - 1] // 2, _base[k] // 2) for k in range(1, len(score))] + [0]
    use_art = bool(getattr(behavior_model, "use_art", False))
    segs_f0, segs_loud = [], []
    segs_bright, segs_noise = [], []
    if hasattr(behavior_model, "last_idx"):
        behavior_model.last_idx = None  # new phrase: contiguous retrieval starts over

    # precompute onsets so each note's gaps are O(1)
    _onsets = []
    _cum = 0.0
    for s in score:
        _onsets.append(s.get("onset", _cum))
        _cum = _onsets[-1] + s["dur"]

    prev_traj = None
    for i, note in enumerate(score):
        midi, dur = note["midi"], note["dur"]
        if grid_lock:
            n = _base[i] + _ov[i] // 2 + (_ov[i + 1] - _ov[i + 1] // 2)
        else:
            n = max(4, int(dur * FPS))

        if i > 0:
            prev_gap = max(0.0, float(_onsets[i] - (_onsets[i - 1] + score[i - 1]["dur"])))
        else:
            prev_gap = 1.0
        if i < len(score) - 1:
            next_gap = max(0.0, float(_onsets[i + 1] - (_onsets[i] + dur)))
        else:
            next_gap = 1.0
        base_feat = [
            float(midi),
            dur,
            prev_gap,
            next_gap,
            1.0 if i == 0 else 0.0,
            1.0 if i == len(score) - 1 else 0.0,
        ]
        if use_art:
            base_feat.append(float(note.get("art", 0)))
        feat = np.array(base_feat, np.float32)

        art_i = int(note.get("art", 0))
        # A library in auto-vibrato mode (desktop app, see ConditionedNN.enable_auto_vibrato) decides for a plain note
        # whether it is played with vibrato: the note it retrieves may come from its clear-vibrato entries.
        # In a library where real vibrato is rare (vibrato_rare, e.g. the trumpet) a vibrato label is decided the same way:
        # its labeled notes mostly wobble without a vibrato rate, and playing them as vibrato sounds unsteady.
        # A note marked "straight" is plain by the user's decision: it searches the plain entries only.
        straight = art_i == 0 and bool(note.get("straight"))
        auto = bool(getattr(behavior_model, "auto_vibrato", False)) and not straight and (
            art_i == 0 or (art_i == 1 and bool(getattr(behavior_model, "vibrato_rare", False)))
        )
        retime = preserve_vibrato_rate and (art_i == 1 or auto) and vibrato_source == "retrieval"
        retrieve = getattr(behavior_model, "predict_with_duration", None) if retime else None
        kwargs = {}
        if (
            (concat_lambda > 0 or contiguity > 0)
            and prev_traj is not None
            and getattr(behavior_model, "supports_concat", False)
        ):
            kwargs = dict(prev_traj=prev_traj, concat_lambda=concat_lambda, contiguity=contiguity)
        if straight and getattr(behavior_model, "auto_vibrato", False):
            kwargs = dict(kwargs, plain_only=True)
        if retrieve is None:
            traj = behavior_model.predict(feat, **kwargs)
            source_duration = None
        else:
            traj, source_duration = retrieve(feat, **kwargs)
        if auto:
            if behavior_model.picked_vibrato():
                art_i = 1  # the retrieved note vibrates: process it as a vibrato note from here on
            else:
                art_i = 0
                source_duration = None
        pitch_d = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 48), traj[0])
        if source_duration is not None:
            from neural.vibrato_retime import retime_cycles

            pitch_d = retime_cycles(traj[0], source_duration, FPS, pitch_d)
        energy_d = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 48), traj[1]) * traj_gain
        if extra_dims:
            segs_bright.append(
                np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 48), traj[2]) * traj_gain
            )
            segs_noise.append(
                np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 48), traj[3]) * traj_gain
            )
        # Intonation anchoring: recorded trajectories carry the performer's tuning error (mean ≠ 0), and traj_gain would amplify it.
        # Plain and vibrato notes subtract the trajectory mean (keep shape, remove bias). Slides anchor the tail so they land on the target note.
        if art_i == 2:
            anchor = pitch_d[-max(1, n // 4) :].mean()
        elif sustain_anchor and n >= 8:
            anchor = float(np.median(pitch_d[int(0.4 * n) :]))
        else:
            anchor = pitch_d.mean()
        pitch_d = (pitch_d - anchor) * traj_gain

        # Slide interval alignment: retrieval features carry no interval direction, so a retrieved slide may not match the
        # melodic interval in size or direction. Timing (when and how fast) comes from the retrieved trajectory's progress
        # curve. Size and direction come from the score interval: start on the previous note and land exactly on this one.
        if art_i == 2 and i > 0:
            interval = (float(score[i - 1]["midi"]) - float(midi)) * 100.0
            if abs(interval) > 1.0:
                # Slide progress = net fraction of the displacement covered (made monotonic, clamped). Cumulative |displacement|
                # fails here: release jitter at the tail dilutes it, so progress plateaus near 85% and pitch hangs short by interval×15%.
                s = pitch_d - float(np.median(pitch_d[:3]))
                # Normalize by the median of the hold section (50% to 85%), not the last frame. Some library trajectories sit 50 c off
                # for the whole hold and correct only at release; normalizing by the last frame would reproduce that off-pitch plateau.
                hold = float(np.median(s[int(0.5 * n) : max(int(0.5 * n) + 2, int(0.85 * n))]))
                u = None
                if abs(hold) > 5.0:
                    u = np.clip(np.maximum.accumulate(s / hold), 0.0, 1.0)
                    # Discard library "slides" that finish within the first 15% (a jump) or have not started
                    # by 60% (a hold, then a jump).
                    t95 = int(np.argmax(u >= 0.95))
                    t05 = int(np.argmax(u >= 0.05))
                    if t95 < max(2, int(0.15 * n)) or t05 > int(0.6 * n):
                        u = None
                if u is None:
                    # fallback: a fast shift-style slide (a violin shift takes about 50 to 120 ms)
                    sl = max(2, min(int(0.12 * FPS), int(n * 0.4)))
                    u = np.ones(n)
                    t01 = np.linspace(0.0, 1.0, sl)
                    u[:sl] = t01 * t01 * (3.0 - 2.0 * t01)
                    resid = np.zeros(n)  # a fake slide's texture contains the jump itself, so none is added back
                else:
                    # Residual = micro texture left after removing the retrieved trajectory's own slide curve
                    # (overshoot and settle, vibrato after the slide, tail jitter), on the trajectory's own timing.
                    resid_raw = s - hold * u
                    # The slide curve itself does not reuse the retrieved progress curve: made monotonic, a jittery trajectory turns into
                    # a staircase (each backward jitter adds a plateau) and whole-tone slides smear. Only the duration is kept (t95,
                    # clamped to the 50 to 200 ms shift range), with a smoothstep shape, which sounds like a string shift.
                    sl = int(
                        np.clip(t95, max(2, int(0.05 * FPS)), min(int(0.2 * FPS), max(2, n // 2)))
                    )
                    u = np.ones(n)
                    t01 = np.linspace(0.0, 1.0, sl)
                    u[:sl] = t01 * t01 * (3.0 - 2.0 * t01)
                    t95 = sl
                    # Re-anchor to zero after landing and remove the linear trend (vocal trajectories keep drifting up after landing,
                    # ending about +30 c sharp; detrending keeps the jitter). Clamp to ±40 c so no slide shape leaks through, and fade in
                    # with progress so the residual does not disturb intonation during the slide.
                    land = resid_raw[t95:]
                    if len(land) >= 4:
                        x01 = np.arange(len(land), dtype=np.float64)
                        resid_raw[t95:] = land - np.polyval(np.polyfit(x01, land, 1), x01)
                    resid_raw = resid_raw - float(np.median(resid_raw[t95:]))
                    resid = np.clip(resid_raw, -40.0, 40.0) * u
                pitch_d = interval * (1.0 - u) + resid

        # Attack stabilization: the first frames can carry the performer's pitch instability (especially as the bow bites),
        # so pitch_d fades in from 0 over the first 30 ms. Slides are exempt: their initial offset is the previous note.
        onset_frames = max(1, int(0.030 * FPS))
        if art_i != 2 and onset_frames < n:
            fade = np.linspace(0.0, 1.0, onset_frames)
            pitch_d[:onset_frames] *= fade

        # Plain-note vibrato suppression: URMP "plain" trajectories often contain natural vibrato, which erases the plain/vibrato contrast.
        # A 3 Hz lowpass keeps slow drift and removes the vibrato band.
        if label_processing == "full" and art_i == 0 and n >= 8:
            from scipy.signal import butter, sosfiltfilt

            cutoff = 3.0  # Hz
            nyq = FPS / 2.0
            if sustain_anchor:
                # Clamp before the filter too: a jump of several hundred cents early in the source note (a tracking
                # error, a pluck transient) otherwise rings through the low-pass and leaves the held part 15 to 25
                # cents off even though it was centered.
                pitch_d = np.clip(pitch_d, -50.0, 50.0)
            if cutoff < nyq:
                sos = butter(2, cutoff / nyq, btype="low", output="sos")
                pitch_d = sosfiltfilt(sos, pitch_d, padlen=min(n - 1, 9))
            # Attack scoops in the vocal library reach ±400 c and put the first third of fast notes out of tune.
            # Clamping to ±50 c keeps slow drift and cuts large scoops.
            pitch_d = np.clip(pitch_d, -50.0, 50.0)

        # Vibrato detrend and clamp: library trajectories (especially vocal) often carry drift below 2 Hz. Subtracting it keeps
        # the pitch center and leaves the 5 to 7 Hz oscillation as is. Clamping to ±35 c prevents overly wide vibrato.
        if label_processing == "full" and art_i == 1:
            if n >= 8:
                from scipy.signal import butter, sosfiltfilt

                nyq = FPS / 2.0
                sos_d = butter(2, 2.0 / nyq, btype="low", output="sos")
                pitch_d = pitch_d - sosfiltfilt(sos_d, pitch_d, padlen=min(n - 1, 9))
            pitch_d = np.clip(pitch_d, -35.0, 35.0)

        # uniform mode (ablation): every note detrended and clamped to ±50 c whatever its label
        if label_processing == "uniform" and art_i != 2:
            if n >= 8:
                from scipy.signal import butter, sosfiltfilt

                nyq = FPS / 2.0
                sos_u = butter(2, 2.0 / nyq, btype="low", output="sos")
                pitch_d = pitch_d - sosfiltfilt(sos_u, pitch_d)
            pitch_d = np.clip(pitch_d, -50.0, 50.0)

        # vibrato model branch: for art=1 the learned model replaces the retrieved pitch trajectory
        if vibrato_source == "model" and art_i == 1 and vibrato_predictor is not None:
            prev_gap_v = prev_gap
            next_gap_v = next_gap
            vib_cents, _ = vibrato_predictor.synth(
                midi,
                dur,
                prev_gap_v,
                next_gap_v,
                1.0 if i == 0 else 0.0,
                1.0 if i == len(score) - 1 else 0.0,
                art_i,
                instrument_idx=instrument_idx,
                n_frames=n,
                randomness=randomness,
            )
            pitch_d = vib_cents

        f0_seg = _m2f(midi) * 2.0 ** (pitch_d / 1200.0)

        t = np.arange(n) / FPS
        if envelope == "sustain":
            # Bowed-string envelope by position in the phrase. Notes inside a phrase are slurred and do not re-attack;
            # otherwise every boundary gets a -13 dB pit and the line stutters (worst inside slides).
            base = np.ones(n)
            if i == 0 and attack_s is not None:
                a = max(1, min(int(float(attack_s) * FPS), n // 2))
                u = np.linspace(0.0, 1.0, a)
                base[:a] = 0.05 + 0.95 * (u * u * (3.0 - 2.0 * u))  # phrase start, the source's own attack time
            elif i == 0:
                a = min(n, max(1, int(0.03 * FPS)))
                base[:a] = np.linspace(0.05, 1.0, a)  # phrase start: a real attack
            elif not inner_rule:
                pass  # no rule-based attack inside the phrase, left to the energy trajectory
            elif art_i == 2:
                a = max(1, int(0.02 * FPS))
                base[:a] = np.linspace(0.9, 1.0, a)  # slide: slurred slide-in, almost no dip
            else:
                a = max(1, int(0.02 * FPS))
                base[:a] = np.linspace(0.6, 1.0, a)  # note change within the phrase: light attack
            if i == len(score) - 1:
                r = max(1, int(min(0.06, dur * 0.2) * FPS))
                base[-r:] *= np.linspace(1.0, 0.3, r)  # phrase end: bow release
            elif not inner_rule:
                pass
            else:
                nxt_slide = int(score[i + 1].get("art", 0)) == 2
                r = max(1, int(min(0.04, dur * 0.15) * FPS))
                base[-r:] *= np.linspace(1.0, 0.95 if nxt_slide else 0.8, r)
        else:
            base = np.exp(-t / max(dur * 0.6, 0.2))
            a = max(1, int(0.008 * FPS))
            base[:a] *= np.linspace(0.01, 1.0, a)
        log_e = np.log(base + 1e-7)
        log_e = (log_e - log_e.mean()) / (log_e.std() + 1e-5)
        # Floor the troughs of inner notes after z-scoring. Per-note standardization keeps each note's dynamic arc, but
        # boundaries inside a phrase must not drop into deep pits. The phrase-start attack and phrase-end release keep full depth.
        if 0 < i < len(score) - 1:
            log_e = np.maximum(log_e, -1.0)
        loud_seg = log_e + energy_d * energy_gain

        # Vibrato AM: in bowed vibrato, loudness rises and falls at the vibrato rate as harmonics move through body resonances.
        # Couple about 15% of the pitch_d oscillation into loudness.
        if label_processing == "full" and art_i == 1 and n >= 8:
            from scipy.signal import detrend as _detrend

            pitch_osc = _detrend(pitch_d)
            peak = np.abs(pitch_osc).max() + 1e-6
            am = 0.15 * (pitch_osc / peak)  # ±15% loudness modulation
            loud_seg = loud_seg + am

        segs_f0.append(f0_seg.astype(np.float64))
        segs_loud.append(loud_seg.astype(np.float64))
        prev_traj = traj

    total = sum(len(s) for s in segs_f0)
    f0_out = np.zeros(total, np.float64)
    loud_out = np.zeros(total, np.float64)
    w_f0 = np.zeros(total, np.float64)
    w_loud = np.zeros(total, np.float64)
    br_out = np.zeros(total, np.float64)
    nz_out = np.zeros(total, np.float64)
    pos = 0
    for i in range(len(segs_f0)):
        n = len(segs_f0[i])
        env = np.ones(n)
        if grid_lock:
            fi, fo = _ov[i], _ov[i + 1]
        else:
            fi = min(cf, n // 2) if i > 0 else 0
            fo = min(cf, n // 2) if i < len(segs_f0) - 1 else 0
        if fi:
            env[:fi] *= np.linspace(0, 1, fi)
        if fo:
            env[-fo:] *= np.linspace(1, 0, fo)

        if pitch_glide:
            env_f0 = env
        else:
            # no f0 crossfade: the first half of the overlap belongs to the previous note, the second half to this one
            env_f0 = np.ones(n)
            if fi:
                env_f0[: fi // 2] = 0.0
            if fo:
                keep = fo - fo // 2  # the first half of the tail overlap still belongs to this note
                env_f0[n - fo + keep :] = 0.0

        if i > 0:
            pos -= _ov[i] if grid_lock else min(cf, len(segs_f0[i - 1]) // 2, n // 2)
        end = pos + n
        f0_out[pos:end] += segs_f0[i] * env_f0
        loud_out[pos:end] += segs_loud[i] * env
        if extra_dims:
            br_out[pos:end] += segs_bright[i] * env
            nz_out[pos:end] += segs_noise[i] * env
        w_f0[pos:end] += env_f0
        w_loud[pos:end] += env
        pos = end
    T = pos
    # fill frames with zero f0 weight (gaps at hard-switch boundaries) by interpolation
    sw_f0 = w_f0[:T].copy()
    f0_n = f0_out[:T] / np.maximum(sw_f0, 1e-8)
    hole = sw_f0 < 1e-8
    if hole.any():
        idx = np.where(~hole)[0]
        f0_n = np.interp(np.arange(T), idx, f0_n[idx])
    sw_l = np.maximum(w_loud[:T], 1e-8)
    loud_n = loud_out[:T] / sw_l
    if connection is not None:
        if not grid_lock:
            raise ValueError("connection requires grid_lock=True (note-change frames are computed on the score grid)")
        loud_n = apply_connection(loud_n, _starts[1:-1], connection)
    f0_t = torch.tensor(f0_n)[None, :, None].float()
    loud_t = torch.tensor(loud_n)[None, :, None].float()
    if extra_dims:
        return f0_t, loud_t, br_out[:T] / sw_l, nz_out[:T] / sw_l
    return f0_t, loud_t


@torch.no_grad()
def render(model_path, f0, loud, device=None, noise_gain=1.0):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = DDSP(dropout=0.0).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    y = model(f0.to(device), loud.to(device), noise_gain=noise_gain).cpu().numpy()[0]
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)


def _mute_template(template, tau=0.15):
    """Palm mute: overlay a fast decay on the real template -> a short muted sound."""
    t = np.arange(len(template)) / FPS
    lin = np.exp(template) * np.exp(-t / tau)
    lg = np.log(lin + 1e-6)
    return (lg - lg.mean()) / (lg.std() + 1e-5)


def render_midi(model_path, score, template, device=None, vib_rate=5.5):
    """Monophonic MIDI phrase -> neural timbre. Articulations are shaped in the f0 and loudness curves:

    f0: pluck/legato/slide/bend/vibrato/trill (square-wave alternation of two notes)/gliss (long glissando).
    Loudness: mute/tremolo (fast repeated attacks)/swell (fade-in, no pluck attack).
    Each attack places the loudness template; legato and slide do not re-attack (the decay continues, only f0 slides).
    """
    frames = [max(2, int(s["dur"] * FPS)) for s in score]
    total = sum(frames)
    f0 = np.zeros(total, np.float64)
    loud = np.full(total, float(template[-1]), np.float64)  # default: template tail (continued decay)
    cum, prev = 0, None
    for seg, n in zip(score, frames):
        midi = seg["midi"]
        art = seg.get("art", "pluck")
        tt = np.arange(n) / FPS
        sf0 = np.full(n, _m2f(midi))
        if art in ("legato", "slide") and prev is not None:  # continuation: slide f0, no re-attack
            sl = max(2, int(n * (0.22 if art == "legato" else 0.4)))
            sf0[:sl] = _m2f(prev) * (_m2f(midi) / _m2f(prev)) ** np.linspace(0, 1, sl)
        elif art == "trill":  # trill: square-wave alternation between this note and this note+iv
            iv = seg.get("trill", 2)
            rate = seg.get("trill_rate", 8.0)
            sf0 = _m2f(midi) * 2 ** ((np.sin(2 * np.pi * rate * tt) > 0) * iv / 12.0)
        elif art == "gliss":  # long glissando: slide the whole note to the target
            tgt = seg.get("gliss_to", midi + 7)
            sf0 = _m2f(midi) * (_m2f(tgt) / _m2f(midi)) ** np.linspace(0, 1, n)
        if art == "bend":  # string bend: rise to +bend semitones within about bend_ms, then hold
            b = seg.get("bend", 2.0)
            h = max(2, min(n - 1, int(seg.get("bend_ms", 170) / 1000.0 * FPS)))
            sf0[:h] *= 2 ** (np.linspace(0, b, h) / 12.0)
            sf0[h:] *= 2 ** (b / 12.0)
        if seg.get("vibrato"):
            vu = np.clip((tt - 0.07) / 0.16, 0.0, 1.0)  # vibrato bloom (earlier onset and faster fade-in than control_from_score)
            ve = vu * vu * (3.0 - 2.0 * vu)
            sf0 *= 2 ** (ve * seg["vibrato"] * np.sin(2 * np.pi * vib_rate * tt) / 1200.0)
        f0[cum : cum + n] = sf0
        # ---- Loudness ----
        if art in ("legato", "slide"):  # continued decay, loud untouched
            pass
        elif art == "tremolo":  # tremolo: place the template repeatedly and fast
            period = max(2, int(FPS / seg.get("trem_rate", 10.0)))
            for st in range(0, n, period):
                m = min(len(template), n - st)
                loud[cum + st : cum + st + m] = template[:m]
        elif art == "swell":  # swell: raised-cosine fade-in, no pluck attack
            r = min(n, max(2, int(n * seg.get("swell_frac", 0.5))))
            base, peak = float(template[-1]), float(np.percentile(template, 75))
            seg_loud = np.full(n, peak)
            seg_loud[:r] = base + (peak - base) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, r)))
            loud[cum : cum + n] = seg_loud
        else:  # pluck/bend/trill/gliss/mute: single attack
            tpl = _mute_template(template) if art == "mute" else template
            m = min(len(tpl), total - cum)
            loud[cum : cum + m] = tpl[:m]
        cum += n
        prev = midi
    f0t = torch.tensor(f0)[None, :, None].float()
    lot = torch.tensor(loud)[None, :, None].float()
    return render(model_path, f0t, lot, device)


def render_strum(model_path, chord, template, dur=1.6, spread_ms=110, device=None):
    """Strum: chord notes triggered across spread_ms (the neural timbre is monophonic, so staggered renders are summed as audio).

    spread_ms sets the strum speed: small for a tight strum, large for a slow string-by-string roll.
    """
    offs = np.linspace(0, spread_ms, len(chord))
    parts = []
    for m, off in zip(chord, offs):
        y = render_midi(model_path, [{"midi": int(m), "dur": dur}], template, device)
        parts.append((int(SR * off / 1000.0), np.asarray(y)))
    total = max(s + len(y) for s, y in parts)
    buf = np.zeros(total, np.float64)
    for s, y in parts:
        buf[s : s + len(y)] += y
    return (buf / (np.max(np.abs(buf)) + 1e-9) * 0.9).astype(np.float32)


def control_from_cooked(
    cooked, template, tail_s=1.0, vib_rate=5.5, vib_max_cents=50.0, bend_is_semitones=True
):
    """Cooked events from the gesture engine -> 250 Hz (f0, loudness) control track (ControlFrame).

    Monophonic: on = pluck (place template), legato/slide = continued decay with only f0 sliding, bend/vibrato = f0 modulation over time.
    Chord strums are polyphonic and go through render_strum.
    """
    events = sorted(cooked, key=lambda e: e[0])
    onsets = [
        (int(round(e[0] * FPS)), e[1], e[2], e[5])
        for e in events
        if e[1] in ("on", "legato", "slide")
    ]
    if not onsets:
        z = np.zeros(int(FPS))
        return z, np.full_like(z, float(template[-1]))
    n = int(round((events[-1][0] + tail_s) * FPS)) + 1
    f0 = np.zeros(n, np.float64)
    loud = np.full(n, float(template[-1]), np.float64)
    first = onsets[0][0]
    if first > 0:
        loud[:first] = float(template[-1]) - 6.0  # near silence before the first note
    for k, (fr, art, note, frm) in enumerate(onsets):
        nxt = onsets[k + 1][0] if k + 1 < len(onsets) else n
        nxt = max(nxt, fr + 2)
        seg = np.full(nxt - fr, _m2f(note))
        if art in ("legato", "slide") and frm is not None and frm >= 0:
            r = min(nxt - fr, max(2, int((nxt - fr) * (0.22 if art == "legato" else 0.4))))
            seg[:r] = _m2f(frm) * (_m2f(note) / _m2f(frm)) ** np.linspace(0, 1, r)
        f0[fr:nxt] = seg
        if art == "on":  # pluck: place the template
            m = min(len(template), n - fr)
            loud[fr : fr + m] = template[:m]
    # bend / vibrato: hold from the event time until the next event of the same kind (a value of 0 switches it off)
    bend = np.zeros(n)
    vib = np.zeros(n)
    for e in events:
        fr = min(n - 1, int(round(e[0] * FPS)))
        if e[1] == "bend":
            bend[fr:] = float(e[4]) if bend_is_semitones else float(e[4]) / 8192.0 * 2.0
        elif e[1] == "vibrato":
            vib[fr:] = float(e[4]) * vib_max_cents
    tt = np.arange(n) / FPS
    f0 = f0 * 2 ** (bend / 12.0) * 2 ** (vib * np.sin(2 * np.pi * vib_rate * tt) / 1200.0)
    return f0, loud


def render_performance(model_path, raw_events, template, library=None, device=None):
    """Live MIDI performance -> neural timbre. raw: [(t, kind, note, vel[, val])].

    GestureInterpreter classifies the events as pluck/legato/slide/bend/vibrato, control_from_cooked
    builds (f0, loudness), and the DDSP timbre renders it.
    """
    from runtime.gesture import GestureInterpreter

    cooked = GestureInterpreter(library=library).process(raw_events)
    f0, loud = control_from_cooked(cooked, template)
    f0t = torch.tensor(f0)[None, :, None].float()
    lot = torch.tensor(loud)[None, :, None].float()
    return render(model_path, f0t, lot, device)


def main(argv=None):
    import soundfile as sf

    out = Path("assets/demos")
    out.mkdir(parents=True, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    # guitar phrase: a few plucked notes -> slide -> vibrato on the last note
    guitar_score = [
        {"midi": 60, "dur": 0.5},
        {"midi": 64, "dur": 0.5},
        {"midi": 67, "dur": 0.5},
        {"midi": 69, "dur": 0.6, "slide": True},
        {"midi": 67, "dur": 0.5},
        {"midi": 64, "dur": 1.2, "vibrato": 30},
    ]
    f0, lo, onsets = control_from_score(guitar_score)
    # prefer the acoustic guitar model if available, otherwise fall back to the Fender
    g_model = (
        "assets/demos/ddsp_acoustic_guitar.pt"
        if Path("assets/demos/ddsp_acoustic_guitar.pt").exists()
        and _is_new_arch("assets/demos/ddsp_acoustic_guitar.pt")
        else "assets/demos/ddsp_fender_strat.pt"
    )
    try:
        y = render(g_model, f0, lo, dev)
        sf.write(out / "perform_guitar_neural.wav", y, SR)
        print(f"articulation × neural guitar ({Path(g_model).stem}) -> perform_guitar_neural.wav")
    except Exception as e:
        print(f"  guitar render skipped: {str(e)[:60]}")

    # bass line: root-fifth-octave -> slide -> vibrato
    bass_score = [
        {"midi": 40, "dur": 0.45, "decay": 2.5},
        {"midi": 40, "dur": 0.45, "decay": 2.5},
        {"midi": 47, "dur": 0.45, "decay": 2.5},
        {"midi": 52, "dur": 0.5, "decay": 2.5},
        {"midi": 55, "dur": 0.7, "slide": True, "decay": 2.0},
        {"midi": 52, "dur": 1.0, "vibrato": 25, "decay": 1.5},
    ]
    f0b, lob, onb = control_from_score(bass_score)
    try:
        if not _is_new_arch("assets/demos/ddsp_electric_bass.pt"):
            raise RuntimeError("the electric bass model uses the old architecture; retrain it with neural.train_ddsp")
        yb = render("assets/demos/ddsp_electric_bass.pt", f0b, lob, dev)
        sf.write(out / "perform_bass_neural.wav", yb, SR)
        print("articulation × neural electric bass -> perform_bass_neural.wav")
    except Exception as e:
        print(f"  bass render skipped: {str(e)[:60]}")
    # ---- per-articulation demo (MIDI-driven, real Fender note as the loudness template) ----
    fender = "assets/demos/ddsp_fender_strat.pt"
    datasets = os.environ.get("QUILL_DATASETS", str(Path.home() / "Desktop/MT/datasets"))
    note_src = (
        datasets + "/IDMT-SMT-GUITAR_V2/"
        "dataset1/Fender Strat Clean Neck SC/audio/G53-45105-1111-00006.wav"
    )
    if Path(fender).exists() and Path(note_src).exists():
        tmpl = note_template(note_src)
        arts = {
            "pluck": [{"midi": 64, "dur": 1.4}],  # single pluck
            "legato": [
                {"midi": 60, "dur": 0.45},
                {"midi": 64, "dur": 0.45, "art": "legato"},
                {"midi": 67, "dur": 1.0, "art": "legato"},
            ],  # hammer-on/pull-off legato (one pluck)
            "slide": [{"midi": 60, "dur": 0.5}, {"midi": 67, "dur": 1.2, "art": "slide"}],
            "mute": [
                {"midi": 52, "dur": 0.4, "art": "mute"},
                {"midi": 52, "dur": 0.4, "art": "mute"},
                {"midi": 52, "dur": 0.4, "art": "mute"},
                {"midi": 52, "dur": 0.4, "art": "mute"},
            ],
            "bend": [{"midi": 67, "dur": 1.6, "art": "bend", "bend": 2.0}],  # string bend + whole tone
            "vibrato": [{"midi": 64, "dur": 1.6, "vibrato": 35}],
        }
        for name, sc in arts.items():
            try:
                y = render_midi(fender, sc, tmpl, dev)
                y = (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)
                sf.write(out / f"art_{name}.wav", y, SR)
                print(f"  articulation[{name}] -> art_{name}.wav")
            except Exception as e:
                print(f"  articulation[{name}] skipped: {str(e)[:60]}")
        try:  # strum an E major chord
            ys = render_strum(fender, [40, 47, 52, 56, 59, 64], tmpl, device=dev)
            sf.write(out / "art_strum.wav", ys, SR)
            print("  articulation[strum] -> art_strum.wav")
        except Exception as e:
            print(f"  articulation[strum] skipped: {str(e)[:60]}")

    # ---- closed-loop demo: real MIDI events -> gesture engine classifies articulation -> neural timbre ----
    if Path(fender).exists() and Path(note_src).exists():
        # an expressive phrase: pluck 60 -> hammer-on 62 (+2 semitones=legato) -> slide 67 (+5=slide) -> vibrato CC
        raw = [
            (0.00, "on", 60, 100),
            (0.45, "on", 62, 96),
            (0.50, "off", 60, 0),
            (0.90, "on", 67, 100),
            (0.95, "off", 62, 0),
            (1.40, "cc", 1, 0, 110),  # vibrato depth 110/127
            (2.40, "off", 67, 0),
        ]
        try:
            y = render_performance(fender, raw, tmpl, device=dev)
            y = (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)
            sf.write(out / "perform_midi_gesture.wav", y, SR)
            print("  closed loop [MIDI->gesture engine->neural timbre] -> perform_midi_gesture.wav")
        except Exception as e:
            print(f"  closed-loop demo skipped: {str(e)[:80]}")

    # ---- electric bass: articulations + closed loop ----
    bass_model = "assets/demos/ddsp_electric_bass.pt"
    bass_note = datasets + "/IDMT-SMT-BASS/ES/NO/BS_1_EQ_1_FS_NO_1_0.wav"
    if Path(bass_model).exists() and _is_new_arch(bass_model) and Path(bass_note).exists():
        btmpl = note_template(bass_note)
        bass_arts = {  # bass range (E1=28..G2=43)
            "pluck": [{"midi": 33, "dur": 1.4}],  # A1 fingerstyle
            "legato": [
                {"midi": 28, "dur": 0.5},
                {"midi": 31, "dur": 0.5, "art": "legato"},
                {"midi": 33, "dur": 1.0, "art": "legato"},
            ],
            "slide": [{"midi": 28, "dur": 0.5}, {"midi": 35, "dur": 1.2, "art": "slide"}],
            "mute": [{"midi": 33, "dur": 0.35, "art": "mute"}] * 4,  # muted staccato
            "vibrato": [{"midi": 33, "dur": 1.6, "vibrato": 25}],
        }
        for name, sc in bass_arts.items():
            try:
                y = render_midi(bass_model, sc, btmpl, dev)
                y = (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)
                sf.write(out / f"bass_art_{name}.wav", y, SR)
                print(f"  bass articulation[{name}] -> bass_art_{name}.wav")
            except Exception as e:
                print(f"  bass articulation[{name}] skipped: {str(e)[:60]}")
        # closed-loop bassline: pluck root -> hammer-on -> octave -> slide back (real MIDI -> gesture engine -> neural bass)
        raw_bass = [
            (0.00, "on", 28, 110),
            (0.50, "off", 28, 0),  # E1 pluck
            (0.50, "on", 28, 100),
            (0.95, "on", 31, 90),  # hammer-on +3 (legato)
            (1.00, "off", 28, 0),
            (1.40, "off", 31, 0),
            (1.40, "on", 40, 105),
            (1.90, "off", 40, 0),  # E2 octave
            (1.90, "on", 40, 100),
            (2.30, "on", 35, 95),  # slide to B1 (-5=slide)
            (2.35, "off", 40, 0),
            (3.10, "off", 35, 0),
        ]
        try:
            yb = render_performance(bass_model, raw_bass, btmpl, device=dev)
            yb = (yb / (np.max(np.abs(yb)) + 1e-9) * 0.9).astype(np.float32)
            sf.write(out / "perform_midi_bass.wav", yb, SR)
            print("  closed loop [MIDI->gesture engine->neural bass] -> perform_midi_bass.wav")
        except Exception as e:
            print(f"  bass closed loop skipped: {str(e)[:80]}")

    print("\nControlFrame -> DDSP integration: gesture score (notes + slides + vibrato) -> neural timbre.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
