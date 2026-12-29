"""Local excitation evidence on a saved note bank, independent of the receiver.

Only an input gesture triggers sound. Secondary peaks in a single annotated
note provide examples, never an instruction to retrigger on a held key.
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.drive import Drive, pulses, ring
from desktop.linked import MODES as LINKED_MODES
from desktop.energy import Energy
from neural.perform import FPS

KINDS = ("sustain", "pulsed", "impact")
MODES = LINKED_MODES + ("label_flow", "label_path", "label_mixed", "label_events") + tuple("label_" + k for k in KINDS)


@dataclass(frozen=True)
class Event:
    time: float
    row: int
    kind: str
    value: float


@dataclass(frozen=True)
class LocalDrive:
    profiles: dict
    events: tuple
    default: str

    @classmethod
    def fit(cls, bank, global_drive):
        if global_drive is None or not bank.meta:
            return None
        ref = bank.reference
        hop, origin = float(ref.level_hop), float(ref.level_start)
        power = 10 ** (np.clip(np.asarray(ref.levels, float), -100, 15) / 10)

        def smooth(seconds):
            return 10 * np.log10(gaussian_filter1d(power, seconds / hop))

        broad, narrow = smooth(0.075), smooth(0.018)
        order = sorted(range(len(bank.meta)), key=lambda i: bank.meta[i]["t_on"])
        starts = np.array([bank.meta[i]["t_on"] - origin for i in order])
        hits, renewals = [], []
        _, rates, tails, clock = ring(broad, hop, positions=hits)
        paths, gaps = pulses(narrow, hop, starts, positions=renewals)
        # Require a distinct rise at two scales before declaring a decay.
        # Slow changes of bow level often fit a straight dB line too.
        strikes = []
        for i, rate, tail in zip(hits, rates, tails):
            lo = max(0, i - round(0.42 / hop))
            if lo >= i or broad[i] - broad[lo:i].min() < 7 or narrow[i] - narrow[lo:i].min() < 15:
                continue
            j = max(0, np.searchsorted(starts, i * hop + 0.04, side="right") - 1)
            row = order[j]
            if i * hop > starts[j] + bank.meta[row]["dur"] + 0.16:
                continue
            strikes.append((Event(float(i * hop + origin), row, "impact", float(rate)), tail))
        # A repeated onset within a long annotation is a separate example.
        # Discard isolated matches and do not assign every gap a class.
        if len(strikes) < 2:
            strikes = []
        busy = {e.row for e, _ in strikes}
        repeated = []
        for (j, i, dip), curve, gap in zip(renewals, paths, gaps):
            row = order[j]
            if row in busy or abs(starts[j] - i * hop) > 0.20:
                continue
            repeated.append((Event(float(i * hop + origin), row, "pulsed", float(gap)), curve))
        if len(repeated) < 3:
            repeated = []
        busy.update(e.row for e, _ in repeated)
        sustained = []
        for j, row in enumerate(order):
            dur = bank.meta[row]["dur"]
            if row in busy or dur < 0.60:
                continue
            lo = max(0, round((starts[j] + 0.08) / hop))
            end = min(len(broad), round((starts[j] + 0.86 * dur) / hop))
            z = broad[lo:end]
            if len(z) < 6 or np.ptp(z) > 23 or np.mean(z >= z.max() - 10) < 0.55:
                continue
            # Reject obvious steep short plucks left out by the wide window.
            if np.median(z[: len(z) // 3]) - np.median(z[-len(z) // 3 :]) > 7:
                continue
            sustained.append(Event(float(starts[j] + origin), row, "sustain", float(dur)))
        profiles = {}
        events = []
        for kind, examples in zip(
            KINDS, [sustained, [e for e, _ in repeated], [e for e, _ in strikes]]
        ):
            if len(examples) < 2:
                continue
            rows = sorted({e.row for e in examples})
            local = SimpleNamespace(reference=ref, meta=[bank.meta[i] for i in rows])
            energy = Energy.fit(local, allow_short=True)
            if energy is None:
                continue
            pulse = np.zeros(65)
            gap = fall = 0.0
            residual = np.zeros_like(energy.body)
            if kind == "impact":
                fall = float(np.median([e.value for e in examples]))
                age = np.arange(len(residual)) / FPS
                residual = np.interp(
                    age, clock, np.median([v for _, v in strikes], axis=0), right=0.0
                ).clip(-2.5, 2.5)
                residual *= np.clip((clock[-1] - age) / 0.28, 0.0, 1.0)
            if kind == "pulsed":
                pulse = np.clip(np.median([v for _, v in repeated], axis=0), -16, 0)
                gap = float(np.median([e.value for e in examples]))
            energy = replace(
                energy, fall=fall, examples=len(examples) if fall else 0, count=len(rows)
            )
            profiles[kind] = Drive(energy, kind, len(examples), len(rows), pulse, gap, residual)
            events.extend(examples)
        # A single kind gains no routing freedom. Retain the validated
        # whole-take control, including its short pluck fallback.
        if len(profiles) < 2 or (global_drive.energy.fall and "impact" not in profiles):
            profiles = {global_drive.kind: global_drive}
            events = [e for e in events if e.kind == global_drive.kind]
        default = (
            global_drive.kind
            if global_drive.kind in profiles
            else max(profiles, key=lambda k: profiles[k].count)
        )
        return cls(profiles, tuple(sorted(events, key=lambda e: e.time)), default)

    def select(self, request, velocity, joined, interval, gap):
        """A transparent playable mapping, never a prediction of key-up."""
        if request in self.profiles:
            return request
        if len(self.profiles) == 1:
            return self.default
        if joined and "sustain" in self.profiles:
            return "sustain"
        pulse = self.profiles.get("pulsed")
        if pulse and not joined and interval is not None:
            ratio = interval / pulse.interval
            if 0.40 <= ratio <= 1.55 and gap is not None and gap <= 0.24:
                return "pulsed"
        if not joined and velocity >= 104 and "impact" in self.profiles:
            return "impact"
        if "sustain" in self.profiles:
            return "sustain"
        return self.default

    def summary(self):
        return {k: sum(e.kind == k for e in self.events) for k in self.profiles}


def respond(change, pressure, support, early, held):
    """Map the same action to different receiver partials using its learned
    attack/body contrast and confidence. No donor spectral coordinates.

    The two trailing windows are response priors, not measured time constants.
    Use a convex blend so this cannot push the decoder beyond its fitted range.
    """
    import torch

    width = round(0.104 * FPS)
    z = torch.nn.functional.pad(change.transpose(1, 2), (width - 1, 0), mode="replicate")
    lag = torch.nn.functional.avg_pool1d(z, width, stride=1).transpose(1, 2)
    memory = torch.sigmoid((held - early) / 2)
    target = torch.lerp(change, lag, memory)
    return torch.lerp(pressure, target, 0.64 * support.clamp(0.0, 1.0))
