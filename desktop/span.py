"""Estimate missing keys from one receiver. No instrument labels or donor spectra.

The private regression coefficients are used only during Auto capture. The
keyboard sees a compact per-key table, never a corpus or a training model.
"""
import json
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import torch

from desktop.acoustics import FPS, GRID, PARTS, observations

ORDER = np.arange(1, PARTS + 1)
OFFSET = 12 * np.log2(ORDER)


def summarize(obs):
    note, pitch, _, level, weight, db = obs
    rows = []
    for i in np.unique(note):
        active = note == i
        ok = weight[active] > 0
        rows.append(np.r_[round(np.median(pitch[active])), np.median(level[active]),
                          db[active].mean(0), ok.all(0)])
    return np.asarray(rows)


def features(rows, query):
    """Interpolate by order, by physical frequency and by local pitch slope."""
    keys, group = np.unique(rows[:, 0], return_inverse=True)
    values = np.clip(rows[:, 2:2+PARTS], -50., 0.)
    mask = rows[:, 2+PARTS:]
    count = np.eye(len(keys))[group].T
    mass = count @ mask
    valid = mass > 0
    means = (count @ (values * mask)) / np.maximum(1., mass)
    base = (means * valid).sum(0) / valid.sum(0).clip(min=1)
    base[~valid.any(0)] = -50.
    offsets = (means - base) * valid
    distance = query[:, None] - keys
    gap = np.min(abs(distance), axis=1)
    close = np.exp(-.5*((abs(distance)-gap[:, None])/2.2)**2)
    near = (close @ offsets) / (.25 + close @ valid)
    x = keys - keys.mean()
    slope = (x @ offsets) / (x @ x + 25.)
    pos = query - keys.mean()
    linear = np.clip(pos[:, None]*slope, -12., 12.)
    # Cross-order evidence: sample a smooth envelope at each target partial's
    # frequency. A resonance can move to another harmonic as the key changes.
    freqs = keys[:, None] + OFFSET
    bins = np.arange(15., 146., .5)
    kernel = np.exp(-.5*((bins[:, None]-freqs[valid])/1.55)**2)
    target = query[:, None] + OFFSET
    total = kernel.sum(1)
    def lookup(y):
        return np.interp(target, bins, y)
    confidence = lookup(total/(1.+total))
    envelope = lookup((kernel @ means[valid])/(total+.001))
    colour = lookup((kernel @ offsets[valid])/(total+1.))
    prior = np.clip(base + .52*near + .55*colour, -50., 0.)
    contrast = np.pad(base, 1, mode='edge')
    mean_db = np.mean(base[:8])
    fields = [
        (base+22.)/14., near/6., linear/8., colour/5.,
        confidence*(envelope-base)/12., confidence,
        (contrast[:-2]-base)/16., (contrast[2:]-base)/16.,
        (target-90.)/24., (query[:, None]-60.)/17., (OFFSET-31.)/20.,
        np.minimum(gap[:, None]/8., 2.), np.clip(pos[:, None]/9., -2., 2.),
        (mean_db+18.)/10., (base[0]+4.)/7.,
        (base[1::2][:4].mean()-base[::2][:4].mean())/10.,
        np.std(offsets, axis=0)/8., np.minimum(1., valid.sum(0)/4.),
        np.minimum(1., (count.sum(1) @ valid)/6.),
    ]
    return np.stack(np.broadcast_arrays(*fields), -1).clip(-4,4), prior, gap, valid.sum(0)


def parameters(path):
    """Fixed, small MLP with no pickle or executable checkpoint."""
    shape = [(19,32),(32,),(32,16),(16,),(16,1),(1,)]
    with np.load(path, allow_pickle=False) as data:
        params = [data[f'w{i}'].T for i in range(6)]
    for val, dims in zip(params, shape):
        if val.shape != dims or not np.isfinite(val).all() or np.max(abs(val)) > 20:
            raise ValueError("Invalid register prior")
    return params


def predict(x, params):
    for w,b in zip(params[::2],params[1::2]):
        x = x @ w + b
        if x.shape[-1] > 1:
            x = np.tanh(x)
    return np.clip(8*x[...,0], -13., 13.)


def learn(audio, sr, style, prior=None):
    obs = observations(audio, sr, style)
    if obs is None:
        return None
    rows = summarize(obs)
    if len(rows)<5 or len(set(rows[:,0]))<3:
        return None
    x, target, gap, counts = features(rows, GRID)
    learned = prior is not None and Path(prior).is_file()
    scale = 1.
    keys = np.unique(rows[:,0])
    if learned:
        params = parameters(prior)
        target += predict(x, params)
        # Hide each observed key, never individual frames from the same key.
        # Estimate the systematic colour bias of the population model for
        # this particular capture. Shrink corrections for small recordings.
        errors = []
        for key in keys:
            held = rows[:,0] == key
            inputs, base, _, available = features(rows[~held], np.array([key]))
            proposal = (base+predict(inputs, params))[0]
            ref = np.median(rows[held, 2:2+PARTS], axis=0)
            valid_key = (available>=2) & (rows[held, 2+PARTS:].mean(0)>.75)
            errors.append((ref-proposal).clip(-12.,12.)*valid_key)
        errors = np.asarray(errors)
        target += .42*errors.sum(0)/(len(keys)+3.)
        mae = np.abs(errors[:,:8]).mean()
        scale = np.clip(1.-.12*(mae-5.), .70, 1.)
    # Preserve every transcribed key even if the note was too short for
    # the spectral estimator. Avoid switching on a vibrato's excursions.
    with np.load(style, allow_pickle=False) as z:
        notes = json.loads(str(z["meta"]))
    recorded = set(map(int,keys)) | {round(n["midi"]) for n in notes}
    valid = GRID[:,None]+OFFSET < 69+12*np.log2(7300./440)
    magnitude = 10**(target.clip(-50., 0.)/20.)*valid
    magnitude /= np.linalg.norm(magnitude, axis=1, keepdims=True).clip(min=1.e-6)
    support = valid * np.minimum(1., counts/3.)
    support *= ((gap>0)*np.exp(-.5*(gap/11.)**2))[:,None]
    support *= scale
    support[np.isin(GRID, list(recorded))] = 0.
    return dict(version=1, learned=learned, keys=sorted(recorded),
                shape=(20*np.log10(magnitude.clip(min=.0032))).round(3).tolist(),
                support=support.round(4).tolist())



class KeyResponse:
    """Apply a bounded correction for a missing MIDI key, before gesture colour."""

    def __init__(self, profile, acoustic):
        if profile.get("version") != 1:
            raise ValueError("Unknown key response")
        def table(name, low, high):
            x = torch.tensor(profile[name], dtype=torch.float32)
            if x.shape != (len(GRID), PARTS) or not torch.all((x >= low) & (x <= high)):
                raise ValueError("Invalid key response")
            return x
        self.shape = table("shape", -50., .01)
        self.support = table("support", 0., 1.)
        self.key = ContextVar("receiver_midi_key", default=None)
        self.acoustic = acoustic

    def __call__(self, module, args, output):
        key = self.key.get()
        ctx = self.acoustic.state.get()
        if key is None or ctx is None or ctx[1] is None or not GRID[0] <= key <= GRID[-1]:
            return output
        idx = int(round(key)) - int(GRID[0])
        support = self.support[idx]
        if not support.any():
            return output
        prefix, hz = ctx
        amp, h, noise = output
        if h.shape[-1] < PARTS or h.shape[1] <= prefix:
            return output
        partial = h[:, :, :PARTS]
        measured = partial / partial.norm(dim=-1, keepdim=True).clamp_min(1.e-8)
        time = ((torch.arange(h.shape[1], dtype=h.dtype)-prefix)/FPS)[None,:,None]
        # Refer to the key rather than reclassifying every vibrato cycle. Ease
        # off during wide slides, where the original response is more reliable.
        cents = 12 * torch.log2(hz.clamp_min(1.) / (440.*2**((key-69)/12)))
        stable = ((2.5-cents.abs())/1.75).clamp(0.,1.)
        blend = ((time-.012)/.046).clamp(0.,1.)
        amount = .80 * support * stable * blend.square() * (3.-2.*blend)
        if not torch.any(amount):
            return output
        level = (args[1]-self.acoustic.neutral)/.48
        touch = (self.acoustic.touch.get()-94.)/55.
        force = (level+.45*touch).clamp(-1.,1.)
        beta = self.acoustic.beta
        colour = (force*beta[0]+(torch.exp(-time.clamp_min(0.)/.065)-.18)*beta[1]
                  +(.65-torch.exp(-(time-.12).clamp_min(0.)/.32))*beta[2])
        diff = self.shape[idx] + .40*colour - 6.0206*torch.log2(measured.clamp_min(.001))
        # Do not reopen masked harmonics or amplify the noise branch.
        # Extrapolated weak upper partials are easily confused with breath
        # and bow noise. Reduce boosts in low-evidence bands.
        strength = ((self.shape[idx]+42.)/18.).clamp(.15,1.)
        correction = diff.clamp(-12.,0.) + strength*diff.clamp(0.,10.)
        gain = torch.exp2(amount*correction/6.0206)
        changed = h.clone()
        changed[:,:,:PARTS] = partial*gain

        def rms(x):
            return x.norm(dim=-1,keepdim=True)/(x.sum(-1,keepdim=True)+1.e-8)
        scale = (rms(h)+1.e-8)/(rms(changed)+1.e-8)
        return amp*scale,changed,noise
