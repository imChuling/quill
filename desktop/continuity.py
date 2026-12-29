"""Read-only index of local gestures, with causal tempo and note-boundary tracking."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.linked import Linked, Navigator, extract
from desktop.boundary import ramp
from neural.perform import FPS


class Tracker(Navigator):
    """Maintain several possible playing rates for each reference position."""

    def __init__(self, meta, rows, rates=(0.72, 0.86, 1.0, 1.16, 1.39)):
        super().__init__(meta, rows)
        self.rates = np.array(rates)[:, None]
        self.prior = 0.50 * abs(np.log2(self.rates))

    def advance(self, mode, step, elapsed, velocity, first=None):
        touch = np.minimum(abs(self.level - (velocity - 80) / 7) / 7, 1.5)
        if elapsed is None or self.cost is None:
            self.reset()
            self.cost = 0.24 * touch + self.prior
            self.pos = int(np.argmin(touch))
            if first is not None and np.any(self.rows == first):
                self.pos = int(np.argmax(self.rows == first))
        else:
            # Allow local changes of tempo without re-entering at a new note.
            old = np.minimum(
                self.cost, 0.38 + self.cost.min(axis=0, keepdims=True) + self.prior
            )
            cost = old + 2.60
            for skip, loss in enumerate((0.0, 0.88, 1.62), 1):
                if skip >= len(self.rows):
                    break
                dt = np.maximum(0.035, self.time[skip:] - self.time[:-skip])
                dp = self.pitch[skip:] - self.pitch[:-skip]
                interval = np.minimum(abs(dp - step) / 0.94, 2.6)
                spacing = abs(np.log2(dt * self.rates / max(0.035, elapsed)))
                local = interval + np.minimum(1.45 * spacing, 2.0) + 0.14 * touch[skip:]
                cost[:, skip:] = np.minimum(
                    cost[:, skip:], 0.87 * old[:, :-skip] + loss + local
                )
            cost = np.minimum(cost, 4.4 + 0.25 * touch + self.prior)
            cost -= cost.min()
            # Relative pitch and IOI back to each of the last five keys.
            # Require a single tempo hypothesis to explain the entire prefix.
            self.history = [(step, elapsed)] + [
                (a + step, b + elapsed) for a, b in self.history[:4]
            ]
            pref = np.zeros_like(cost)
            if mode != "pace":
                for i, (leap, span) in enumerate(self.history):
                    d = ((self.leap - leap) / 0.74) ** 2
                    lag = (self.span[None, :, :] * self.rates[:, :, None] - span) / (
                        0.052 + 0.12 * span
                    )
                    support = np.exp(-0.5 * (d + lag**2).min(axis=2))
                    pref -= (1.45 / (1 + 0.2 * i)) * support
            pref[:, self.pos] += 0.62
            pref[:, (self.pos + 1) % len(self.rows)] -= 0.32
            self.pos = int((cost + pref).min(axis=0).argmin())
            self.cost = cost
        return int(self.rows[self.pos])


def restarts(ref, m):
    """Conservative same-pitch reattacks. Never add MIDI events or edit the bank."""
    step = ref.level_hop
    if m["dur"] < 0.9 or not (0 < step <= 0.02):
        return []
    a = max(0, round((m["t_on"] - ref.level_start) / step))
    b = a + round(m["dur"] / step)
    levels = np.asarray(ref.levels[a:b], float)
    if len(levels) < 0.8 / step or not np.isfinite(levels).all():
        return []
    smooth = gaussian_filter1d(levels, 0.009 / step)
    peaks, _ = find_peaks(-smooth, prominence=4.0, distance=0.34 / step)
    result = []
    for k in peaks:
        if min(k, len(smooth) - k) * step < 0.30:
            continue
        pre = np.median(smooth[k - round(0.16 / step) : k - round(0.035 / step)])
        post = np.median(smooth[k + round(0.035 / step) : k + round(0.16 / step)])
        drop = pre - smooth[k]
        recovery = post - smooth[k]
        if drop < 7 or recovery < 3.5 or max(drop, recovery) > 28:
            continue
        # A reduction in effort alone is insufficient. Check both flanks
        # against the note centre and require a quick loss of energy.
        at = (a + k) * step + ref.level_start
        time = at + np.array([-0.11, -0.07, 0.075, 0.115])
        hz = np.interp(time / ref.pitch_hop, np.arange(len(ref.hz)), ref.hz)
        ratio = hz / (440 * 2 ** ((m["midi"] - 69) / 12))
        if not np.all((ratio > 0.974) & (ratio < 1.026)):
            continue
        if smooth[k - round(0.058 / step)] - smooth[k] < 5:
            continue
        result.append((at, float(post), float((drop + recovery) * 0.5)))
    return result


class Continuity(Linked):
    def __init__(self, player, source):
        self.recovery = source.recovery
        self.outgoing = dict(source.outgoing)
        self.contours = dict(source.contours)
        self.meta = list(player.bank.meta)
        ref = player.bank.reference
        self.parents = {}
        valid = []
        for j, row in enumerate(source.nav.rows):
            valid.append(row)
            if row not in source.contours:
                continue
            m = self.meta[row]
            end = m["t_on"] + m["dur"]
            if j + 1 < len(source.nav.rows):
                end = min(end, source.nav.time[j + 1])
            prior = row
            for at, post, depth in restarts(ref, m):
                if at > end - 0.29 or at - self.meta[prior]["t_on"] < 0.29:
                    continue
                extra = len(self.meta)
                new = dict(m, t_on=at, level_db=post, dur=end - at)
                tail = extract(ref, extra, new, end - at)
                length = at - self.meta[prior]["t_on"]
                front = extract(
                    ref, prior, self.meta[prior], length, player.fine_pitch.get(prior)
                )
                if front is None or tail is None:
                    continue
                self.contours[prior] = front
                self.contours[extra] = tail
                self.meta.append(new)
                self.parents[extra] = int(row)
                if prior in self.outgoing:
                    self.outgoing[extra] = self.outgoing[prior]
                self.outgoing[prior] = depth
                valid.append(extra)
                prior = extra
        self.nav = Tracker(self.meta, valid)
        self.prepare_holds()

    def choose(self, p, mode, key, velocity, now):
        fresh = p.last_on is None or (
            p.last_off is not None and now - p.last_off >= 1.2
        )
        anchor = p.linked.anchor(p, velocity) if fresh else None
        return self.nav.advance(
            "adaptive",
            0 if fresh else key - p.last_pitch,
            None if fresh else now - p.last_on,
            velocity,
            anchor,
        )

    def prepare_holds(self):
        # Only borrow a continuation from a longer, voiced observation of
        # this same take. A donor's absolute pitch is not a selection input.
        from dataclasses import replace

        long_rows = [i for i, c in self.contours.items() if len(c.level) >= 0.72 * FPS]
        self.extended = {}
        self.continued = {}
        if not long_rows:
            return
        # Bound setup cost for very long captures. Keep time coverage.
        if len(long_rows) > 64:
            long_rows = [
                long_rows[i] for i in np.linspace(0, len(long_rows) - 1, 64, dtype=int)
            ]
        levels = np.array([self.meta[i]["level_db"] for i in long_rows])
        lengths = np.array([len(self.contours[i].level) for i in long_rows])
        for row, path in self.contours.items():
            n = len(path.level)
            if n >= 0.78 * FPS or lengths.max() < n + 0.27 * FPS:
                continue
            # Match the joint shape around the handoff, excluding the
            # incoming attack. Early cutoffs get a longer, gentle transition.
            width = min(round(0.092 * FPS), n // 2)
            left = slice(n - width, n)
            best = None
            for i in np.argsort(
                abs(levels - self.meta[row]["level_db"]) / 8
                - np.minimum(lengths / FPS, 1.4)
            )[:12]:
                j = long_rows[i]
                other = self.contours[j]
                if lengths[i] < n + 0.27 * FPS:
                    continue
                # Search for a compatible phase without looping. Use samples
                # from one row for pitch, energy and pressure throughout.
                size = int(min(0.23 * FPS, lengths[i] - n - 0.25 * FPS)) + 1
                starts = np.arange(size)
                window = starts[:, None] + np.arange(n - width, n)
                dist = (
                    np.mean((other.cents[window] - path.cents[left]) ** 2, axis=1) / 160
                )
                dist += (
                    np.mean((other.level[window] - path.level[left]) ** 2, axis=1) / 9
                )
                dist += 0.09 * abs(levels[i] - self.meta[row]["level_db"])
                dist += np.maximum(0, 1.35 - (lengths[i] - starts) / FPS)
                k = int(dist.argmin())
                best = min(best or (np.inf, j, 0), (float(dist[k]), j, k))
            if best is None or best[0] > 4.8:
                continue
            _, j, k = best
            other = self.contours[j]
            t = np.arange(len(other.level) - k)
            mix = ramp((t - n + width * 0.56) / (0.128 * FPS))
            ix = np.minimum(t, n - 1)

            def join(old, new):
                return old[ix] * (1 - mix) + new[k:] * mix

            # Preserve the original dynamics at the join, then relax the
            # envelope offset as the longer motion takes over.
            delta = np.clip(
                np.mean(path.level[left] - other.level[k + n - width : k + n]), -4, 4
            )
            relax = 1 - ramp((t - n) / (0.40 * FPS))
            contour = replace(
                path,
                cents=join(path.cents, other.cents),
                level=join(path.level, other.level) + mix * delta * relax,
                effort=join(path.effort, other.effort),
            )
            self.extended[row] = contour
            self.continued[row] = (other.start + k / FPS, n / FPS)

    def apply(self, g, ctl, key, strength, row, decision):
        out = super().apply(g, ctl, key, strength, row, decision)
        if hasattr(g, "linked"):
            entry = g.linked
            entry["parent"] = self.parents.get(row, int(row))
            if g.local_kind == "sustain" and row in self.continued:
                entry["continuation"], entry["handoff"] = self.continued[row]
        # The old release treatment only acts after a real key/pedal up.
        if g.local_kind != "impact" and row in self.outgoing and strength > 0:
            self.damp(g, row, strength)
        return out

    def damp(self, g, row, strength):
        """Shallow edges release more slowly. Start only on actual key/pedal up."""
        if g.local_kind == "impact" or row not in self.outgoing or strength <= 0:
            return
        depth = np.clip(self.outgoing[row], 2, 22)
        t = np.arange(round(0.22 * FPS) + 1) / FPS
        strong = ramp((depth - 6) / 15)
        loss = (depth + 2) * (
            1 - np.exp(-((t / (0.050 - 0.034 * strong)) ** 1.6))
        ) + 43 * t
        tail = 10 ** (-loss / 20) * (1 - ramp((t - 0.165) / 0.055))
        orig = np.interp(
            np.arange(len(t)),
            np.arange(len(g.energy_release)),
            g.energy_release,
            right=0,
        )
        g.energy_release = orig + min(1.0, strength) * (tail - orig)
