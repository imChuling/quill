"""Offline duration stress test and held-out pitch-trajectory ablation.

Run from the repository root: python -m tools.eval_vibrato_retime
Writes per-note measurements, a summary and an A/B audio example in checkpoints/eval/vibrato_retime.
"""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, detrend, hilbert, periodogram, sosfiltfilt

from neural.ddsp import SR
from neural.neural_take import ConditionedNN, NeuralTake
from neural.perform import FPS, control_from_behavior
from neural.vibrato_retime import retime_cycles
from tools.eval_join_cost import group_of, load_library, track_of

OUT = Path(__file__).resolve().parents[1] / "checkpoints/eval/vibrato_retime"
SEED = 41
TIMBRES = ("violin", "trumpet")


def describe(cents):
    """Measurements on a 250 Hz grid. Reject weak or spectrally diffuse rate estimates."""
    x = detrend(cents)
    x -= gaussian_filter1d(x, 0.10 * FPS)
    env = np.sqrt(gaussian_filter1d(x**2, 0.04 * FPS))
    threshold = max(3, float(np.quantile(env, 0.9)) * 0.35)
    active = np.flatnonzero(env >= threshold)
    freq, power = periodogram(x, FPS, window="hann", nfft=max(4096, len(x)))
    band = (freq >= 1.5) & (freq <= 16)
    peak = freq[band][np.argmax(power[band])]
    concentrated = power[abs(freq - peak) < 1.25].sum() / max(power[band].sum(), 1e-12)
    rate = peak if len(active) and peak * len(x) / FPS >= 2 and concentrated >= 0.4 else np.nan
    return dict(
        rate_hz=rate,
        depth_cents=float(np.std(x)),
        onset_frac=active[0] / len(x) if len(active) else np.nan,
    )


def audio_cents(y, midi):
    """Estimate f0 from the rendered fundamental's phase, independent of the control stream."""
    nominal = 440 * 2 ** ((midi - 69) / 12)
    band = butter(3, [nominal * 0.72, nominal * 1.32], btype="bandpass", fs=SR, output="sos")
    fundamental = hilbert(sosfiltfilt(band, y))
    phase = np.unwrap(np.angle(fundamental))
    hz = gaussian_filter1d(np.gradient(phase) * SR / (2 * np.pi), SR * 0.004)
    times = np.arange(0, len(y), int(SR / FPS))
    valid = (
        (abs(fundamental[times]) > 0.04 * np.quantile(abs(fundamental), 0.9))
        & (hz[times] > 0.8 * nominal)
        & (hz[times] < 1.2 * nominal)
        & (times >= 0.025 * SR)
        & (times < len(y) - 0.025 * SR)
    )
    if valid.mean() < 0.65:
        return None
    measured = 1200 * np.log2(hz[times[valid]] / nominal)
    return np.interp(times, times[valid], measured)


def reference(pitch, seconds):
    t = np.linspace(0, len(pitch) - 1, round(seconds * FPS))
    return describe(np.interp(t, np.arange(len(pitch)), pitch))


class Fixed:
    def __init__(self, trajectory, duration):
        self.trajectory, self.duration = trajectory, duration

    def predict(self, feat):
        return self.trajectory

    def predict_with_duration(self, feat):
        return self.trajectory, self.duration


def measure(take, rows, info, pitch_ref, traj, source_dur, target_dur, midi, retime, save=False):
    score = [dict(midi=midi, dur=target_dur, art=1)]
    f0, loud = control_from_behavior(
        score,
        Fixed(traj, source_dur),
        envelope="sustain",
        grid_lock=True,
        preserve_vibrato_rate=retime,
    )
    control = 1200 * np.log2(f0.flatten().numpy() / (440 * 2 ** ((midi - 69) / 12)))

    def record(channel, stats):
        row = dict(**info, channel=channel, source_s=source_dur, target_s=target_dur, midi=midi)
        for key, ref in pitch_ref.items():
            row["ref_" + key] = ref
            row[key] = stats[key] if stats is not None else np.nan
        rows.append(row)

    record("control", describe(control))
    for name in TIMBRES:
        model = take.voice(name).model
        torch.manual_seed(SEED)
        with torch.inference_mode():
            y = model(f0, loud, noise_gain=0.6, noise_gate_db=-1.0).numpy()[0]
        cents = audio_cents(y, midi)
        record(name, describe(cents) if cents is not None else None)
        if save:
            sf.write(OUT / f"{info['test']}_{name}_{info['condition']}.wav", y, SR, subtype="FLOAT")
    return control


def evaluate():
    take = NeuralTake(device="cpu")
    rng = np.random.default_rng(SEED)
    rows, coverage = [], {}
    examples = {}
    for inst in ("violin", "trumpet", "guitar"):
        f, traj, meta, folds, _ = load_library(inst)
        for fold, (train, test) in enumerate(folds):
            nn = ConditionedNN(f[train], traj[train])
            # Reference groups are excluded from the retrieval bank; DDSP decoders are fixed.
            eligible = test[(f[test, 6] == 1) & (f[test, 1] >= 0.55) & (f[test, 1] <= 1.5)]
            for i in rng.choice(eligible, size=min(8, len(eligible)), replace=False):
                base, seconds = nn.predict_with_duration(f[i])
                chosen = nn.last_idx
                pool, dist = nn._pool_and_dist(f[i])
                ordered = pool[np.argsort(dist, kind="stable")]
                similar = ordered[abs(nn.features[ordered, 1] - seconds) <= 0.15 * seconds]
                if len(similar) < 2:
                    continue
                target = float(f[i, 1])
                track = track_of(meta[i])
                info = dict(
                    test="heldout",
                    library=inst,
                    fold=fold,
                    track=track,
                    group=group_of(inst, track),
                    note=meta[i]["note_idx"],
                    ratio=target / seconds,
                )
                ref = reference(traj[i, 0], target)
                variants = [
                    ("linear", base[0], seconds, False, chosen),
                    ("retrieved", base[0], seconds, True, chosen),
                    (
                        "matched",
                        nn.trajectories[similar[1], 0],
                        nn.features[similar[1], 1],
                        True,
                        similar[1],
                    ),
                    ("mean", nn.trajectories[similar, 0].mean(axis=0), None, False, None),
                ]
                for label, pitch, dur, retime, idx in variants:
                    mixed = base.copy()
                    mixed[0] = pitch
                    source = meta[train[idx]] if idx is not None else None
                    desc = dict(
                        info,
                        condition=label,
                        ratio=target / dur if dur is not None else None,
                        selected_track=track_of(source) if source else "",
                        selected_note=source["note_idx"] if source else "",
                        pool_size=len(similar),
                    )
                    first = "heldout" not in examples
                    measured = measure(
                        take, rows, desc, ref, mixed, dur, target, float(f[i, 0]), retime, first
                    )
                    if label == "linear":
                        legacy = measured
                    if label == "retrieved":
                        coverage.setdefault(inst, []).append(
                            (target / seconds, not np.array_equal(legacy, measured))
                        )
                examples.setdefault("heldout", info)

            if inst == "violin" and fold == 0:
                stress_notes = test[(f[test, 6] == 1) & (f[test, 1] >= 0.75) & (f[test, 1] <= 1.25)]
                for i in rng.choice(stress_notes, size=min(16, len(stress_notes)), replace=False):
                    source_dur = float(f[i, 1])
                    ref = reference(traj[i, 0], source_dur)
                    for ratio in (0.6, 1.0, 1.8):
                        info = dict(
                            test="stress",
                            library=inst,
                            fold=fold,
                            track=track_of(meta[i]),
                            group=group_of(inst, track_of(meta[i])),
                            note=meta[i]["note_idx"],
                            ratio=ratio,
                        )
                        grid = np.linspace(0, 47, round(source_dur * ratio * FPS))
                        linear = np.interp(grid, np.arange(48), traj[i, 0])
                        save = (
                            ratio == 1.8
                            and "stress" not in examples
                            and not np.array_equal(
                                retime_cycles(traj[i, 0], source_dur, FPS, linear), linear
                            )
                        )
                        for method, retime in [("linear", False), ("retrieved", True)]:
                            desc = dict(
                                info,
                                condition=method,
                                selected_track=info["track"],
                                selected_note=info["note"],
                                pool_size=1,
                            )
                            measure(
                                take,
                                rows,
                                desc,
                                ref,
                                traj[i],
                                source_dur,
                                source_dur * ratio,
                                69,
                                retime,
                                save,
                            )
                        if save:
                            examples.setdefault("stress", info)
    return rows, coverage, examples


def summarize(rows):
    # Paired errors: for each metric all methods must have a measurable value.
    groups = {}
    for row in rows:
        key = (row["test"], row["ratio"] if row["test"] == "stress" else "all", row["channel"])
        case = (row["library"], row["track"], row["note"])
        groups.setdefault(key, {}).setdefault(case, {})[row["condition"]] = row
    summary = {}
    for key, cases in groups.items():
        metrics = {}
        for metric in ("rate_hz", "depth_cents", "onset_frac"):
            errors = [
                dict((name, abs(r[metric] - r["ref_" + metric])) for name, r in variants.items())
                for variants in cases.values()
            ]
            pairs = [e for e in errors if all(np.isfinite(list(e.values())))]
            metrics[metric] = dict(
                n=len(pairs),
                total=len(errors),
                measurable={k: sum(bool(np.isfinite(e[k])) for e in errors) for k in errors[0]},
                median_abs_error={k: float(np.median([e[k] for e in pairs])) for k in pairs[0]}
                if pairs
                else {},
            )
        summary["/".join(map(str, key))] = metrics
    return summary


def piano_roll_edit():
    """Edit one note twice through the desktop playback/export renderer, with normal retrieval."""
    from ui.bridge_neural import BridgeNeuralMixin

    bridge = BridgeNeuralMixin()
    bridge.params = {"brightness": 0.5, "reverb": 0.0}
    bridge._neural_take = NeuralTake(device="cpu")
    bank = bridge._neural().voice("violin").nn
    edits = []
    for duration in (0.9, 1.62):
        note = dict(midi=69, vel=100, start=0, len=duration, art="vibrato")
        torch.manual_seed(SEED)
        audio, sr = bridge._render_neural([note], "trumpet", {"behavior": "violin"})
        idx = bank.last_idx
        # Exclude the renderer's 0.5 s export tail, just as in the isolated-note test.
        cents = audio_cents(audio[: round(sr * duration)], 69)
        edits.append(
            dict(
                score_s=duration,
                source_track=track_of(bank.meta[idx]),
                source_note=bank.meta[idx]["note_idx"],
                source_s=float(bank.features[idx, 1]),
                source_rate_hz=reference(bank.trajectories[idx, 0], bank.features[idx, 1])[
                    "rate_hz"
                ],
                audio_rate_hz=describe(cents)["rate_hz"] if cents is not None else None,
            )
        )
    return edits


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows, coverage, examples = evaluate()
    # Export listenable examples with a single gain shared by all alternatives of each comparison.
    for test, labels in [
        ("stress", ("linear", "retrieved")),
        ("heldout", ("retrieved", "matched", "mean", "linear")),
    ]:
        if test not in examples:
            continue
        for timbre in TIMBRES:
            paths = [OUT / f"{test}_{timbre}_{label}.wav" for label in labels]
            clips = [sf.read(path)[0] for path in paths]
            gain = 0.8 / max(np.max(np.abs(y)) for y in clips)
            for path, y in zip(paths, clips):
                sf.write(path, gain * y, SR, subtype="PCM_24")
            if test == "stress":
                sf.write(
                    OUT / f"{timbre}_before_after.wav",
                    np.concatenate((gain * clips[0], np.zeros(round(0.4 * SR)), gain * clips[1])),
                    SR,
                    subtype="PCM_24",
                )
    with (OUT / "notes.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        seed=SEED,
        examples=examples,
        metrics=summarize(rows),
        heldout_coverage={},
        piano_roll_edit=piano_roll_edit(),
    )
    for inst, samples in coverage.items():
        ratios, changed = np.array(samples).T
        report["heldout_coverage"][inst] = dict(
            n=len(samples),
            changed=int(changed.sum()),
            ratio_p10_p50_p90=np.quantile(ratios, [0.1, 0.5, 0.9]).tolist(),
        )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
