"""Trained-key timings. No audio buffers, timers or locks on the mixer thread."""

from collections import deque
from dataclasses import dataclass
from math import ceil
from time import perf_counter_ns


@dataclass(slots=True)
class Sustain:
    frames: int
    ready_ns: int | None = None

    def publish(self):
        self.ready_ns = perf_counter_ns()


def _p95(values):
    return round(sorted(values)[ceil(0.95 * len(values)) - 1], 2) if values else None


class KeyMeter:
    """One producer on the key router. Percentiles run only on a status request."""

    def __init__(self):
        self._recent = deque(maxlen=128)

    def queued(self, started_ns, note, sr):
        stamp = getattr(note, "sustain_timing", None)
        if isinstance(stamp, Sustain):
            self._recent.append((started_ns, perf_counter_ns(), stamp, sr))

    def snapshot(self, short_loops):
        attacks, waits, margins = [], [], []
        for started, queued, stamp, sr in tuple(self._recent):
            attacks.append((queued - started) / 1e6)
            ready = stamp.ready_ns
            if ready is not None:
                # The worker can finish before the key router posts the attack.
                wait = max(0, ready - queued) / 1e6
                waits.append(wait)
                margins.append(stamp.frames * 1000 / sr - wait)
        return {
            "keys": len(attacks),
            "attack_p95_ms": _p95(attacks),
            "sustains_ready": len(waits),
            "sustain_wait_p95_ms": _p95(waits),
            "min_margin_ms": round(min(margins), 2) if margins else None,
            "short_loops": short_loops,
        }
