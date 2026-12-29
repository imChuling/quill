"""Relative B articulation on the source clock. No receiver or MIDI lookahead."""
import numpy as np
from neural.perform import FPS
from desktop.boundary import ramp
from desktop.continuous_actions import support, recurrent, inside_turn

MODE = "label_articulation"


def plateau(ref, when):
    """Distinct resting pitches separated by an abrupt, unbroken crossing."""
    h = ref.pitch_hop
    if not 0.001 <= h <= 0.010:
        return
    i, n = round(when / h), round(0.060 / h)
    if i < n or i + n >= len(ref.hz):
        return
    hz = ref.hz[i-n:i+n+1]
    if not np.all(np.isfinite(hz) & (hz > 40)):
        return
    p = 69 + 12 * np.log2(hz.astype(float) / 440)
    k = max(3, round(.032 / h))
    a, b = np.median(p[:k]), np.median(p[-k:])
    if not .76 <= abs(b-a) <= 5.5:
        return
    z = (p-a)/(b-a)
    if np.count_nonzero(np.diff(z >= .5)) != 1:
        return
    if np.count_nonzero((z > .20) & (z < .80)) * h > .024:
        return
    err = np.r_[z[:k], z[-k:] - 1]
    if np.max(abs(err)) > .25 or np.mean(abs(err)) > .072:
        return
    return float(a), float(b)


def boundaries(ref, nav, known, protected, candidates):
    from desktop.motion import Event
    notes = np.asarray(nav.time)
    if not len(notes):
        return []
    out = []
    clean = [(t, pair) for t, _ in candidates if (pair := plateau(ref, t))]
    for i, (t, (a, b)) in enumerate(clean):
        if np.min(abs(notes - t)) < .080:
            continue
        if any(abs(t-e.time) < max(.080, .5*e.width + .036) for e in known):
            continue
        # In recurring motion require at least three abrupt changes between
        # the same pair of centres. One fast half-cycle proves nothing.
        protected_turn = inside_turn(t, protected)
        if protected_turn or recurrent(ref, t):
            peers = [(u, x, y) for u, (x, y) in clean[max(0,i-5):i+6]
                     if abs(u-t) <= (.64 if protected_turn else .45) and
                     max(abs(min(x,y)-min(a,b)), abs(max(x,y)-max(a,b))) < .36]
            if len(peers) < 3 or not any((x-y)*(a-b) < 0 for _, x, y in peers):
                continue
            if protected_turn:
                # Only a dense series of abrupt reciprocal steps can
                # overrule a turn. Require three actual direction changes.
                signs = np.sign([x-y for _, x, y in peers])
                if len(peers) < 5 or np.count_nonzero(np.diff(signs)) < 3:
                    continue
        v = support(ref, t, True)
        if not v or v.confidence < .32:
            continue
        j = np.searchsorted(notes, t)
        if not j:
            continue
        prev = max(notes[j-1], out[-1].time if out else 0.,
                   max((e.time for e in known if e.time < t), default=0.))
        if not .08 <= t-prev <= 2.8:
            continue
        row = nav.rows[np.argmin(abs(notes-t) + .04*abs(nav.pitch-b))]
        out.append(Event(int(row), b-a, float(t-prev), v.dip, v.rise, None,
                         t, a, b, v.confidence, .048))
    return out


# Interpolate decibel differences only. Ignore the donor's absolute gain,
# spectrum and fundamental. Stop before the next known articulation.
TIMES = np.array([.035, .065, .095, .13, .17, .215, .275, .35])


def contour(ref, when, until):
    if not .001 <= ref.level_hop <= .025 or until < .115:
        return
    t = TIMES[TIMES + .02 < until]
    if len(t) < 2:
        return
    x = (when + np.r_[-.095, -.065, t][:, None] +
         np.linspace(-.015, .015, 7) - ref.level_start) / ref.level_hop
    if x.min() < 0 or x.max() >= len(ref.levels)-1:
        return
    i = x.astype(int)
    db = np.median(ref.levels[i] + (x-i)*(ref.levels[i+1]-ref.levels[i]), axis=1)
    if not np.isfinite(db).all() or min(db) < -65 or abs(db[1]-db[0]) > 9:
        return
    return t, np.clip(db[2:] - db[:2].mean(), -9., 8.)


def compile_profiles(router, ref, protected, candidates):
    existing = router.edges + router.extra
    router.steps_only = boundaries(ref, router.router.nav, existing, protected, candidates)
    router.additional = router.extra + router.steps_only
    router.profiles = {}
    clocks = np.sort(np.r_[router.router.nav.time, [t for t, _ in candidates]])
    for e in existing + router.steps_only:
        if e.time not in router.accents:
            accent = support(ref, e.time, True)
            if not accent:
                continue
            router.accents[e.time] = accent
        j = np.searchsorted(clocks, e.time + .070)
        limit = clocks[j]-e.time if j < len(clocks) else .4
        shape = contour(ref, e.time, limit)
        if shape is not None:
            router.profiles[e.time] = shape


def articulate(router, g, strength, prior):
    """Softly track the measured energy contour, bounded, on elapsed context."""
    at = g.linked.get("continuous_at")
    if at not in router.profiles or prior is None or strength <= 0:
        return
    then, prev = prior
    end = round((router.now - then) * FPS)
    if end < .13*FPS or end > len(prev):
        return
    t, rel = router.profiles[at]
    goal = g.boundary.goal
    if len(goal) < .40*FPS:
        return
    centre = np.median(prev[end-round(.11*FPS):end-round(.05*FPS)])
    if not np.isfinite(centre) or centre < -42:
        return
    # Blend the previous body with its local level: transferred accents
    # cannot recursively integrate over a long string of legato notes.
    base = g.prior_db + .5*np.clip(centre-g.prior_db, -3., 3.)
    err = base + rel - np.interp(t * FPS, np.arange(len(goal)), goal)
    trust = min(1., strength) * np.sqrt(g.action_accent.confidence)
    move = trust * 3.1 * np.tanh(.72*err/3.1)
    n = min(len(goal), round((t[-1]+.19)*FPS))
    u = np.arange(n)/FPS
    w = ramp((u-.014)/.042)*(1-ramp((u-t[-1])/.18))
    gain = w*np.interp(u, t, move)
    goal[:n] = np.clip(goal[:n] + gain, -48., 9.)
    g.linked.update(articulation_db=move.round(3).tolist(),
                    plateau=any(e.time == at for e in router.steps_only))

