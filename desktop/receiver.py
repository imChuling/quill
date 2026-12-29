"""Realise a chosen action on the receiving voice, without changing retrieval.

The renderer knows the gesture and the recent keyboard clock, but not when
the key will be released. No player or recording is retained by the worker.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp


_CENTRES = np.geomspace(.079, .54, 8)
_WIDTHS = .021 + .20*_CENTRES


def _basis(t):
    win = ramp((t-.054)/.045)*(1-ramp((t-.50)/.21))
    phi = np.exp(-.5*((t[:,None]-_CENTRES)/_WIDTHS)**2)
    return phi * (win/np.maximum(phi.sum(1), .05))[:,None]


@lru_cache(maxsize=19)
def _projection(tick):
    lengths = np.geomspace(.22, .78, 9)
    weights = .4 + np.exp(-2*np.log(lengths/(tick/50.))**2)
    grid = np.outer([.31,.49,.66], lengths)
    a, b, c = map(_basis, grid)
    reliable = weights*ramp((grid[0]-.055)/.042)
    # Balance note centre and contour. Keep more of the original envelope
    # on weakly constrained short notes.
    w = np.concatenate((1.4*weights, reliable, .68*reliable))
    design = np.vstack((b,c-a,a+c))*w[:,None]
    eye = np.eye(8)
    diff = np.diff(eye,axis=0)
    normal = design.T@design + .17*eye + .26*diff.T@diff
    return grid, np.linalg.solve(normal,design.T*w)


@dataclass(frozen=True)
class Response:
    duration: float
    accent: float
    slope: float
    colour: float
    strength: float
    join: float = 0.
    valley: float = 0.
    habits: bool = False

    def contour(self, time, db):
        """Restore contrast between two body windows while retaining local texture."""
        if len(time)<8 or time[-1]<.16:
            return np.zeros_like(time)
        # The next note is unknown. Minimise accent and contrast error
        # jointly over plausible hold lengths, instead of committing to
        # the duration of the preceding key. Smooth basis, bounded gain.
        if self.habits:
            # Bound the live cache to 19 clock bins and avoid solving an
            # 8-by-8 system in the attack path.
            grid, project = _projection(round(self.duration*50))
            left, center, right = np.interp(grid, time, db)
            accent = np.clip(self.accent*self.strength,-13,7)
            slope = np.clip(self.slope*self.strength,-6.,6.)
            target = np.concatenate(((accent-center).clip(-4,4),
                                     (slope-right+left).clip(-7,7),
                                     (2*accent-right-left).clip(-7,7)))
            out = np.zeros_like(time, dtype=float)
            n = np.searchsorted(time, .71)
            out[:n] = _basis(time[:n]) @ (project @ target).clip(-3.6,3.6)
            return out
        lengths = np.geomspace(.22, .78, 9)
        weights = .4 + np.exp(-2*np.log(lengths/self.duration)**2)
        early, mid, late = lengths*.31, lengths*.49, lengths*.66
        a, b, c = _basis(early), _basis(mid), _basis(late)
        left, center, right = np.interp(np.stack([early,mid,late]),time,db)
        accent = np.clip(self.accent*self.strength,-13,7)
        slope = np.clip(self.slope*self.strength,-6.,6.)
        # Avoid forcing the attack of a short note into the slope estimate.
        reliable = weights*ramp((early-.055)/.042)
        design = np.vstack([b*weights[:,None], (c-a)*reliable[:,None],
                            .55*(a+c)*reliable[:,None]])
        target = np.r_[weights*(accent-center).clip(-4,4),
                       reliable*(slope-right+left).clip(-7,7),
                       .55*reliable*(2*accent-right-left).clip(-7,7)]
        ident = np.eye(8)
        diff = np.diff(ident,axis=0)
        normal = design.T@design + .16*ident + .22*diff.T@diff
        coeff = np.linalg.solve(normal, design.T@target)
        return _basis(time) @ coeff.clip(-3.6,3.6)

    def pitch(self, ctl, key, label, curve, duration):
        """Recover recorded inflections without borrowing attack or release spill."""
        hz, _, fps = ctl[:3]
        if label == 2 or len(hz)<6 or not np.isfinite(curve).all():
            return ctl
        base = 440.*2.**((key-69)/12.)
        cents = 1200.*np.log2(hz/base)
        time = np.arange(len(hz))/fps
        # Keep a measured vibrato's frequency; stretch only the slow
        # settling movement of a plain note in the middle of its body.
        clock = np.clip(duration, .24, .50) if label != 1 else duration
        phase = time / max(.14, clock)
        ref = np.interp(phase, np.linspace(0, 1, len(curve)), curve)
        ref -= np.median(curve[9:37])
        weight = ramp((phase-.085)/.14)*(1-ramp((phase-.72)/.15))
        weight *= ramp(time/.045)*(1-ramp((time-time[-1]+.055)/.055))
        if label == 1:
            # Only a depth adjustment: never average oscillators out of phase.
            region = (phase>.17)&(phase<.76)
            if region.sum()<5:
                return ctl
            span = np.diff(np.percentile(cents[region], [10,90]))[0]
            ideal = np.diff(np.percentile(curve[8:38], [10,90]))[0]
            change = np.clip((ideal*self.strength-span)/max(16,span), -.20,.34)
            correction = change*(cents-gaussian_filter1d(cents,.05*fps))
        else:
            drift = gaussian_filter1d(np.clip(ref, -28., 28.), .022*fps)
            correction = .83*(drift*self.strength - cents)
        shifted = cents + weight*np.clip(correction, -16.,16.)
        return (base*np.exp2(shifted.clip(-35,35)/1200.),*ctl[1:])

    def plan(self, controls, fps):
        """Retain the time profile while restoring relative onset colour."""
        import torch

        out = controls.clone()
        t = torch.arange(out.shape[1],dtype=out.dtype)/fps
        ref = (t >= .28*self.duration) & (t <= .66*self.duration)
        entry = (t >= .036) & (t <= min(.10,.29*self.duration))
        if bool(ref.any() and entry.any()):
            measured = out[0,entry].mean()-out[0,ref].mean()
            delta = (self.colour*self.strength-measured).clamp(-.21,.21)
            attack = ((t-.016)/.025).clamp(0,1)*(1-((t-.075)/.064).clamp(0,1))
            out[0] = (out[0]+.66*delta*attack).clamp(-.45,.45)
        if self.habits:
            # Keep the receiver's own partial balance on uncertain long
            # sustains. Preserve the initial pick, bow or breath transient.
            sustain = ((t-.105)/.105).clamp(0.,1.)
            uncertain = 1. - out[2].clamp(0.,1.)
            out[0] *= 1. - .35*sustain*uncertain
            out[1] = torch.minimum(out[1], -.085*sustain*uncertain)
        return out


def prepare(player, gesture, ctl, key, label, habits=False):
    m = player.bank.meta[player.row]
    b = gesture.boundary
    accent, dip, _, _, slope, colour, length = player.action.values
    # Separate source duration and recent key interval. Both can be
    # unreliable estimates; keep body correction away from the next attack.
    clock = float(np.clip(.65*np.clip(b.interval, .18,.70)
                          + .35*np.clip(2.**length,.18,.70), .26,.62))
    strength = float(np.clip(b.strength,0,1.5))
    join = float(gesture.join) if b.joined and player.action.step else 0.
    previous = player.previous_accent if join else accent
    valley = (.5*(previous+accent) - np.clip(dip,0.,34.))*strength
    profile = Response(clock, float(accent), float(slope), float(colour),
                       strength, join, float(valley), habits)
    time = np.arange(len(b.goal))/ctl[2]
    correction = profile.contour(time,b.goal)
    b.goal = (b.goal + correction).clip(-48.,9.)
    gesture.db = (gesture.db + .65*correction).clip(-24.,9.)
    gesture.receiver = b.receiver = profile
    return profile.pitch(ctl,key,label,player.bank.trajectories[player.row,0],m["dur"])


def spectral_slope(partials, harmonic, axis, target, predicted, weight, base):
    """Invert the local spectral sensitivity of the actual DDSP partials.

    The derivative of log2 centroid w.r.t. log2 harmonic-order tilt is
    the difference between two expectations of log2 harmonic order.
    """
    import torch

    mass = partials.sum(-1,True).clamp_min(1e-8)
    first = (partials*harmonic).sum(-1,True).clamp_min(1e-8)
    sensitivity = ((partials*(harmonic*axis)).sum(-1,True)/first
                   - (partials*axis).sum(-1,True)/mass).clamp_min(0.)
    # Regularized inverse, retaining the unmodified receiver in near-sine
    # regions where no stable inverse exists. No new spectral bins.
    residual = weight*(target-.74*predicted) - sensitivity*base
    update = sensitivity/(sensitivity.square()+.18)*residual
    return base + .76*torch.clamp(update,-.32,.32)


def settle(audio, sr, fps, goal, profile):
    """Measure what survived the actual receiver's envelope and gain limits."""
    from analysis.connection import level_db

    db,t = level_db(audio,sr)
    expected = np.interp(t*fps, np.arange(len(goal)),goal)-20.
    # Do not chase individual cycles, zeros at entry or the noise floor.
    residual = gaussian_filter1d(expected-db,1.4)
    usable = ramp((db+53.)/15.)*ramp((t-.035)/.047)
    correction = np.clip(.72*residual,-3.,2.)*usable
    if profile.join:
        # The previous voice masks the very start. Inspect a full RMS
        # window after the handoff; preserve the earlier key and onset.
        edge = profile.join + .011
        band = (t>=edge) & (t<=edge+.022)
        if band.any():
            actual = np.min(db[band])
            requested = profile.valley - 20.
            change = np.clip(.60*(requested-actual),-2.5,1.5)
            # Don't raise a receiver that is already near silence.
            if change > 0:
                change *= ramp((actual+58.)/18.)
            correction += change*ramp((t-profile.join)/.009)*(1-ramp((t-edge-.012)/.028))
    gain = np.exp2(np.interp(np.arange(len(audio))/sr,t,correction)/6.0206)
    return audio*gain.astype(audio.dtype)

