"""Recorded dynamics for Solo keys. No audio, pitches or score events in this layer."""

import numpy as np


def leading_floor(rows, ref, order):
    """Ignore only an isolated, low-level lead-in pinned to the pYIN floor.

    This affects the Follow cursor only. Keep intentional bass registers,
    weak pickups at normal pitch and every row in the stored library.
    """
    if len(order) < 5 or not hasattr(ref, "hz") or not hasattr(ref, "pitch_hop"):
        return set()
    floor = set()
    fractions = []
    for i in order:
        m = rows[i]
        x = ref.hz[round(m["t_on"]/ref.pitch_hop):round((m["t_on"]+m["dur"])/ref.pitch_hop)]
        if len(x) < 5:
            break
        fraction = np.mean(abs(x - 60.0) < .1)
        if fraction < .65:
            break
        fractions.append(fraction)
        floor.add(i)
    rest = [rows[i] for i in order[len(floor):]]
    if not floor or len(rest)<4:
        return set()
    end = rows[order[len(floor)-1]]
    if rest[0]["t_on"] - end["t_on"] - end["dur"] < .06:
        return set()
    if any("midi" not in m for m in rest) or np.median([m["midi"] for m in rest]) < 55:
        return set()
    contrast = np.median([m["level_db"] for m in rest]) - max(rows[i]["level_db"] for i in floor)
    if contrast < 13.0:
        return set()
    # A long rest can produce a train of false detections. If any segment
    # is long, require repeated floor locks and a clearly separate entry.
    if any(rows[i]["dur"] > .32 for i in floor):
        gap = rest[0]["t_on"] - end["t_on"] - end["dur"]
        if len(floor) < 3 or min(fractions) < .8 or gap < .25 or contrast < 18.0:
            return set()
    return floor


class RecordedPhrase:
    """Stats on the source clock, computed once by the behavior loader."""

    @classmethod
    def from_capture(cls, bank):
        ref = getattr(bank, "reference", None)
        rows = bank.meta
        if ref is None or len(rows) < 2 or not len(ref.levels):
            return None
        if len({m.get("src") for m in rows}) != 1:
            return None
        if not all({"level_db", "t_on", "dur", "note_idx"} <= m.keys() for m in rows):
            return None
        return cls(rows, ref)

    def __init__(self, rows, ref):
        # Rows can be missing after the library's outlier filter.
        self.order = sorted(range(len(rows)), key=lambda i: rows[i]["t_on"])
        levels = np.array([m["level_db"] for m in rows], float)
        self.accents = np.clip(levels - np.median(levels), -10, 6)
        self.edges = {}
        self.attacks = {}
        self.recoveries = {}
        distribution = []
        # Hybrid and Native follow only. Silence can produce a low-confidence pitch
        # detection between phrases. Never change the saved source rows.
        self.quiet = {i for i, value in enumerate(levels)
                      if value < np.median(levels)-24 and rows[i]["dur"] < .35}
        for j, row in enumerate(self.order):
            m = rows[row]
            start = m["t_on"]
            # Only the onset and its immediate surroundings. No release in
            # the held region, including when a short gesture is stretched.
            lo = max(0, int((start - .065 - ref.level_start) / ref.level_hop))
            hi = int((start + min(.16, m["dur"] * .75) - ref.level_start) / ref.level_hop) + 1
            db = np.asarray(ref.levels[lo:hi], float)
            t = ref.level_start + np.arange(lo, lo + len(db)) * ref.level_hop - start
            if not len(db):
                continue
            self.attacks[row] = (t, np.clip(db - levels[row], -24, 3))
            if j == 0:
                continue
            prev = self.order[j - 1]
            if rows[prev]["note_idx"] + 1 != m["note_idx"]:
                continue
            gap = start - rows[prev]["t_on"] - rows[prev]["dur"]
            near = np.flatnonzero(abs(t) <= .06)
            if not len(near):
                continue
            bottom = near[np.argmin(db[near])]
            depth = .5 * (levels[row] + levels[prev]) - db[bottom]
            # Preserve the time to recover halfway in dB. Long rests are
            # represented by a fresh attack, never by delaying the MIDI key.
            recovery = np.flatnonzero((t > t[bottom]) & (db >= .5 * (levels[row] + db[bottom])))
            rise = t[recovery[0]] - t[bottom] if len(recovery) else .06
            self.recoveries[row] = (t[bottom], t, db-levels[row])
            if gap < .35 and row not in self.quiet and prev not in self.quiet:
                distribution.append(depth)
            self.edges[row] = (float(np.clip(depth if gap < .5 else 22, 0, 22)),
                               float(np.clip(rise, .012, .065)), self.accents[prev])

        self.distribution = np.asarray(distribution)
        self.centre_db = max(float(np.median(levels)),float(np.percentile(levels,90))-6.)
        self.lead_in = leading_floor(rows,ref,self.order)
        self.prior_level = {j: levels[i] for i,j in zip(self.order,self.order[1:])}

    def shape(self, row, t, energy, strength, joined):
        """Return a bounded gain. The voice applies velocity and a 20 ms crossfade."""
        # Leave headroom for stronger accents, without each note's peak
        # normalization erasing the phrase. Preserve local breathing.
        accent = self.accents[row]
        db = np.clip(energy * (20 / np.log(10)) * .65, -10, 3)
        if joined and row in self.edges:
            depth, rise, before = self.edges[row]
            # Anchor at the first frame free of the voice's crossfade. The
            # notch is relative to the mean of both notes, not just this one.
            dip = np.clip(depth + .5 * (accent - before), 0, 24)
            u = np.clip((t - .024) / (2 * rise), 0., 1.)
            db = db * u - dip * (.5 + .5 * np.cos(np.pi * u))
        elif row in self.attacks:
            times, curve = self.attacks[row]
            weight = np.clip((min(.115, times[-1]) - t) / .04, 0., 1.)
            db += weight * (np.interp(t, times, curve) - db)
        db = (db + .85 * accent) * strength - min(4, 3 * strength)
        return np.power(10., np.clip(db, -32., 0.) / 20)


def next_valid_row(player, now, skip_lead=False):
    """Skip an isolated near-silent pitch detection in Follow only."""
    if player.last_off is not None and now - player.last_off >= 1.2:
        player.reset()
    order = player.phrase.order
    skipped = player.phrase.quiet
    if skip_lead:
        skipped = skipped | player.phrase.lead_in
    for _ in order:
        if order[player.position] not in skipped:
            break
        player.position = (player.position+1) % len(order)
