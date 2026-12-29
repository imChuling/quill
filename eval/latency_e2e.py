"""Instrumented end-to-end latency on this machine: event push -> first audible sample at the DAC.

What is measured (software clock, PortAudio stream time):
  t_push      stream.time just before the Event is put on the engine queue (the point where the MIDI
              thread or the UI bridge hands a note to the engine)
  t_cb        time_info.currentTime of the callback that drains the event
  t_dac       time_info.outputBufferDacTime of that callback (PortAudio/CoreAudio estimate of when the
              first sample of the buffer reaches the DAC; includes the device-reported output latency)
  onset       first sample in that buffer above -60 dBFS
  compute     perf_counter around process_block in that callback

  event->callback = t_cb - t_push
  callback->DAC   = t_dac - t_cb          (output buffering + device latency as reported by the driver)
  event->DAC      = t_dac + onset/sr - t_push

Not measured: key scan inside the controller, USB/Bluetooth MIDI transport and the CoreMIDI driver
before the mido callback, any latency the device under-reports, the DAC and speaker themselves,
and sound travel to the ear. Output is muted after measurement, so the run is silent.

Usage: python -m eval.latency_e2e [--trials 200] [--device NAME_OR_INDEX] [--out results/latency_e2e.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import measure_render_compute_ms  # noqa: E402
from runtime.engine import Engine, Event  # noqa: E402
from snapshot import load_snapshot  # noqa: E402
from synth.instrument import build_instrument  # noqa: E402

try:
    from quill_config import CFG
except Exception:  # pragma: no cover
    CFG = None

ROOT = Path(__file__).resolve().parents[1]
THRESH = 10 ** (-60 / 20)


def _load_instrument(name):
    """A spectral snapshot from assets/snapshots/<name>.npz as a playable instrument (synth_pad ships with the repo)."""
    p = ROOT / "assets" / "snapshots" / f"{name}.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"no snapshot {p}; pass --snapshot with a file in assets/snapshots/"
        )
    nl = (CFG or {}).get("runtime", {}).get("noise_level", 0.5)
    return build_instrument(load_snapshot(p), noise_level=nl), f"snapshot {p.name}"


def _stats(x):
    x = np.asarray(x, float)
    return {
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def run(trials=200, device=None, snapshot="synth_pad", seed=0):
    import sounddevice as sd

    inst, src = _load_instrument(snapshot)
    eng = Engine(inst, cfg=CFG)
    sr, bs = eng.sr, eng.blocksize
    q = queue.SimpleQueue()
    log = []  # per callback that drained an event: (t_cb, t_dac, onset_samples, compute_ms)
    pending = {"armed": False}
    orig = eng._audio_callback

    def cb(outdata, frames, time_info, status):
        had_event = pending["armed"] and not q.empty()
        t0 = time.perf_counter()
        orig(outdata, frames, time_info, status)
        comp = (time.perf_counter() - t0) * 1000.0
        if had_event:
            x = np.abs(outdata[:, 0])
            idx = np.flatnonzero(x > THRESH)
            onset = int(idx[0]) if idx.size else -1
            log.append((time_info.currentTime, time_info.outputBufferDacTime, onset, comp))
            pending["armed"] = False
        outdata[:] = 0.0  # silent run

    eng._audio_callback = cb
    stream = eng.start(queue=q, device=device)
    dev_info = sd.query_devices(stream.device, "output")
    rng = np.random.default_rng(seed)
    rows = []
    try:
        time.sleep(0.5)  # let the stream settle
        for _ in range(trials):
            time.sleep(
                0.25 + rng.uniform(0, bs / sr)
            )  # release tail done, random phase vs. block clock
            n_before = len(log)
            pending["armed"] = True
            t_push = stream.time
            q.put(Event("on", 60, 110, 0.0))
            deadline = time.perf_counter() + 0.5
            while len(log) == n_before and time.perf_counter() < deadline:
                time.sleep(0.0005)
            q.put(Event("off", 60, 0, 0.0))
            if len(log) == n_before:
                continue
            t_cb, t_dac, onset, comp = log[-1]
            if onset < 0:
                continue
            rows.append(
                {
                    "event_to_callback_ms": (t_cb - t_push) * 1000.0,
                    "callback_to_dac_ms": (t_dac - t_cb) * 1000.0,
                    "onset_in_block_ms": onset / sr * 1000.0,
                    "compute_ms": comp,
                    "event_to_dac_ms": (t_dac + onset / sr - t_push) * 1000.0,
                }
            )
        reported_ms = eng.stream_latency_ms()
        xrun = bool(eng.error_flag)
    finally:
        eng.stop()

    comp_med, comp_p95 = measure_render_compute_ms(Engine(inst, cfg=CFG))
    keys = rows[0].keys() if rows else []
    summary = {k: _stats([r[k] for r in rows]) for k in keys}
    try:
        osv = subprocess.run(
            ["sw_vers", "-productVersion"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        osv = ""
    return {
        "what": "event push -> first sample above -60 dBFS at the DAC, PortAudio stream clock",
        "machine": {
            "cpu": subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            ).stdout.strip(),
            "os": f"macOS {osv}",
            "python": platform.python_version(),
            "portaudio": sd.get_portaudio_version()[1],
        },
        "output_device": dev_info["name"],
        "device_native_sample_rate": dev_info["default_samplerate"],
        "sounddevice_latency_setting": str(sd.default.latency[1]),
        "host_api": sd.query_hostapis(dev_info["hostapi"])["name"],
        "sample_rate": sr,
        "blocksize": bs,
        "block_ms": bs / sr * 1000.0,
        "instrument": src,
        "trials_requested": trials,
        "trials_valid": len(rows),
        "stream_reported_output_latency_ms": reported_ms,
        "status_flag_during_run": xrun,
        "render_compute_16_voices_ms": {"median": comp_med, "p95": comp_p95},
        "summary": summary,
        "not_measured": [
            "key scan inside the MIDI controller",
            "USB or Bluetooth MIDI transport and the CoreMIDI driver before the mido callback",
            "output latency the device does not report to CoreAudio",
            "DAC, speaker and sound travel to the ear",
        ],
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--snapshot", default="synth_pad")
    ap.add_argument("--out", default=str(ROOT / "results" / "latency_e2e.json"))
    a = ap.parse_args(argv)
    dev = int(a.device) if a.device is not None and a.device.isdigit() else a.device
    res = run(a.trials, dev, a.snapshot)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    s = res["summary"]
    print(
        f"device: {res['output_device']} ({res['host_api']}), sr {res['sample_rate']}, block {res['blocksize']}"
    )
    print(
        f"valid trials: {res['trials_valid']}/{res['trials_requested']}, reported output latency {res['stream_reported_output_latency_ms']:.2f} ms"
    )
    for k, v in s.items():
        print(
            f"  {k:<22} median {v['median']:6.2f}  p95 {v['p95']:6.2f}  [{v['min']:.2f}, {v['max']:.2f}] ms"
        )
    print(f"-> {a.out}")


if __name__ == "__main__":
    raise SystemExit(main())
