"""Relative onset inflections learned on the private behavior loader.

Portamento spans the played interval. A scoop stays local to its destination
and retains the source direction even when the new MIDI interval is reversed.
"""

from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit

from desktop.boundary import ramp
from desktop.slide_context import features, movement
from neural.perform import FPS


class Placement:
    """Regularize the pooled gate by B's actual opportunities and examples."""

    def __init__(self, source, x):
        self.source = source
        self.sites = source.sites
        self.steps = np.rint(5 * np.arctanh(np.clip(x[:, 0], -0.999, 0.999)))
        self.dt = x[:, 3]
        sizes = np.abs(self.steps[self.sites])
        self.width = None
        if len(sizes) >= 3:
            common = np.argmax(np.bincount(sizes.astype(int)))
            if np.mean(sizes == common) >= 0.8:
                self.width = int(common)

    def select(self, x, w, rows, available, connected, elapsed, step, balance):
        if (
            not connected
            or not 1 <= abs(step) <= 9
            or elapsed < 0.15
            or not len(self.sites)
        ):
            return 0.0, None
        s = self.source
        p = (
            float(expit(features(x) @ s.weights))
            if s.weights is not None
            else s.predict(x)
        )
        # Reserve a small veto for takes that repeatedly use one interval
        # width. Do not extrapolate a positive preference from a single hit.
        a = np.exp(
            -0.5
            * (
                ((self.steps[self.sites] - step) / 1.55) ** 2
                + ((self.dt[self.sites] - x[3]) / 0.74) ** 2
            )
        )
        correction = 0.0
        if self.width is not None:
            correction = -0.24 * min(2.0, abs(abs(step) - self.width))
        gate = np.clip(0.112 - 0.35 * s.rate, 0.075, 0.105) + 0.16 * max(0.0, -balance)
        # Give a narrow margin only to a corroborated onset. Adjacent MIDI
        # arrivals can move several milliseconds without a change of intent.
        # Never lower the gate solely because of a single observed slide.
        if len(a) >= 3:
            match = np.abs(self.steps[self.sites] - step) < 0.5
            if match.any():
                correction += 0.11 * float(a[match].max())
        score = float(expit(logit(np.clip(p, 0.001, 0.999)) + correction))
        if score < gate:
            return score, None
        best = self.sites[int(np.argmax(a * (0.4 + 0.6 * w[self.sites])))]
        row = int(rows[best])
        return score, row if row in available else None


def scoop_curve(raw, dur):
    """Require a resolved sub-semitone inflection returning to a stable centre."""
    if dur < 0.16 or not np.isfinite(raw).all() or np.shape(raw) != (48,):
        return None
    onset = -movement(raw)
    if not 36 <= abs(onset) <= 100:
        return None
    z = (raw - np.median(raw[24:40])) / onset
    hit = np.flatnonzero(z < 0.20)
    if not len(hit) or not 6 <= hit[0] <= 27:
        return None
    j = int(hit[0])
    if np.median(abs(z[j : j + 6])) > 0.37 or np.max(abs(np.diff(z[: j + 1]))) > 0.58:
        return None
    duration = (j + 3) * dur / 47
    if not 0.045 <= duration <= 0.21:
        return None
    n = round(FPS * duration)
    u = np.linspace(0.0, 1.0, n)
    curve = np.interp(
        u * (j + 3), np.arange(48), gaussian_filter1d(raw.astype(float), 1.1)
    )
    curve -= np.median(raw[24:40])
    return np.clip(curve, -85.0, 85.0) * (1.0 - ramp((u - 0.72) / 0.28))


def span_curve(raw, dur, template):
    """Retain a measured ease-in and arrival time, anchored to MIDI endpoints."""
    delta = movement(raw)
    if abs(delta) < 40:
        return template
    u = (raw - np.median(raw[:3])) / delta
    hits = np.flatnonzero(u >= 0.90)
    if not len(hits) or hits[0] < 6:
        return template
    end = int(hits[0]) + 2
    arrival = np.clip(end * dur / 47.0, 0.073, 0.205)
    n = round(FPS * arrival)
    t = np.linspace(0.0, 1.0, n + 1)
    obs = np.interp(t * end, np.arange(48), gaussian_filter1d(u.astype(float), 1.4))
    obs = np.maximum.accumulate(obs)
    if obs[-1] - obs[0] < 0.55:
        return template
    obs = (obs - obs[0]) / (obs[-1] - obs[0])
    # Constrain step-like F0 errors without replacing the observed curvature.
    shape = 0.54 * obs + 0.46 * ramp(t)
    span = 1.0 - shape
    detail = np.interp(
        t * template.duration * FPS, np.arange(len(template.detail)), template.detail
    )
    detail = np.clip(detail, -18.0, 18.0) * 4 * t * (1.0 - t)
    return replace(template, span=span, detail=detail, duration=n / FPS)


class Inflections:
    def __init__(self, player):
        m = player.policy.fit_model
        x = m.x * m.scale
        self.placement = Placement(player.slide_map, x)
        self.slides = {}
        self.scoops = {}
        self.rows = player.policy.rows
        self.tempo = x[:, 3]
        self.repeat = np.abs(self.placement.steps) < 0.5
        for site in self.placement.sites:
            r = int(self.rows[site])
            self.slides[r] = span_curve(
                player.bank.trajectories[r, 0],
                player.bank.meta[r]["dur"],
                player.techniques.slides[r],
            )
        for i in np.flatnonzero(self.repeat):
            r = int(self.rows[i])
            if r not in player.techniques.slides:
                continue
            curve = scoop_curve(
                player.bank.trajectories[r, 0], player.bank.meta[r]["dur"]
            )
            if curve is not None:
                self.scoops[i] = curve

    def plan(self, state, d, x, step, elapsed, fresh):
        if fresh:
            state.scoop_credit = 0.0
            return d
        if d.slide is not None:
            return replace(d, travel=self.slides[d.slide].duration)
        if len(self.scoops) < 2 or elapsed < 0.15 or abs(step) > 7 or d.manual:
            return d
        # Transfer a repeated-note attack habit more weakly on a changed key.
        weights = np.exp(-0.5 * ((self.tempo - x[3]) / 0.54) ** 2)
        sites = list(self.scoops)
        rate = (weights[sites].sum() + 2 * len(sites) / self.repeat.sum()) / (
            weights[self.repeat].sum() + 2
        )
        state.scoop_credit = min(
            1.0, state.scoop_credit + rate * (1.0 if not step else 0.68)
        )
        if state.scoop_credit < 0.50:
            return d
        state.scoop_credit -= 1.0
        return replace(d, scoop=int(sites[np.argmax(weights[sites])]))

    def apply(self, g, d, ctl, key, strength):
        if d.scoop is None:
            return ctl
        hz = ctl[0].copy()
        curve = self.scoops[d.scoop]
        n = min(len(hz), len(curve))
        mix = 1.0 - ramp((np.linspace(0.0, 1.0, n) - 0.72) / 0.28)
        nominal = 440.0 * 2 ** ((key - 69) / 12)
        target = nominal * np.exp2(curve[:n] * min(strength, 1.0) / 1200)
        hz[:n] += mix * (target - hz[:n])
        g.tech_scoop = int(self.rows[d.scoop])
        return (hz, *ctl[1:])
