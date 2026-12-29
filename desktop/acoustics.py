"""Timbre-only partial envelopes fitted from one capture. No performance ID or PCM."""
import json
from contextvars import ContextVar

import numpy as np
import torch

from desktop.voicing import PARTS, _observe
from neural.ddsp import SR, HOP

GRID = np.arange(20., 109.)
FPS = SR / HOP


def observations(audio, sr, style):
    """Sample several ages per note, with equal total weight per note."""
    with np.load(style, allow_pickle=False) as z:
        notes = json.loads(str(z["meta"]))
        hz, hop = z["reference_hz"], float(z["reference_hop"])
        db = z["reference_db"]
        start, step = float(z["reference_level_start"]), float(z["reference_level_hop"])
    if len(notes) < 4:
        return None
    centre = np.median([m["level_db"] for m in notes])
    ages = np.array([.028,.043,.064,.09,.13,.18,.24,.32,.42,.56,.72,.94,1.25,1.6])
    obs = []
    for i, m in enumerate(notes[::max(1, (len(notes)+119)//120)]):
        if m["dur"] < .15 or m["level_db"] < centre-17:
            continue
        at = ages + m["t_on"]
        f = np.interp(at/hop, np.arange(len(hz)), hz)
        level = np.interp((at-start)/step, np.arange(len(db)), db)-centre
        ref = 440*2**((round(m["midi"])-69)/12)
        good = ((abs(f/ref-1)<.045) & (ages < .83*m["dur"]) & (level > -19)
                & (ages*f>4) & (f>30) & (f<1900) & (at*sr+4*sr/ref<len(audio)))
        if good.sum() >= 3:
            obs.extend(zip(at[good], f[good], ages[good], level[good], [i]*int(good.sum())))
    if not obs:
        return None
    at, f, age, level, note = np.asarray(obs).T
    h, confidence, ok = _observe(audio if audio.ndim==1 else audio.mean(1), sr, at, f)
    h /= np.maximum(1.e-8,np.linalg.norm(h,axis=1,keepdims=True))
    note = note.astype(int)
    weight = ok * (.76 + .24*confidence)
    weight /= np.bincount(note)[note,None]
    return note, 69+12*np.log2(f/440), age, level, weight, 20*np.log10(h.clip(min=.001))


def fit(note, pitch, age, level, weight, db):
    """Separate within-note movement from level differences between registers."""
    keys = np.unique(np.rint(pitch))
    if len(keys)<2 or len(np.unique(note))<4 or not np.any(weight):
        return None
    # Within-pitch centring prevents high notes being learned as loud playing.
    local = np.exp(-.5*((pitch[:,None]-pitch)/.52)**2)
    force = np.clip((level - local@level/local.sum(1))/9.,-1.,1.)
    attack = np.exp(-age/.065)
    late = 1.-np.exp(-np.maximum(0.,age-.12)/.32)
    inputs = np.stack([force,attack,late],1)
    # Estimate a slope only to the extent supported by variation at similar pitches.
    x = inputs-local@inputs/local.sum(1)[:,None]
    mass = local@weight
    y = db - (local@(db*weight))/np.maximum(mass,1.e-8)
    reg = np.diag([.45,.22,.35])
    beta = np.linalg.solve(np.einsum('ni,nj,nk->kij',x,x,weight)+reg,
                           np.einsum('ni,nk,nk->ki',x,y.clip(-12,12),weight)[...,None])[...,0].T
    beta = beta.clip(-7,7)
    body = db - inputs@beta
    near = np.exp(-.5*((GRID[:,None]-pitch)/.68)**2)
    local_mass = near@weight
    broad = (weight*body).sum(0)/weight.sum(0).clip(min=.001)
    shape = (near@(weight*body)+.12*broad)/(local_mass+.12)
    trust = local_mass/(local_mass+.48)
    # No added high-frequency energy where a partial was not reliably recorded.
    trust *= np.minimum(1.,weight.sum(0)/1.5)
    return dict(version=1, notes=len(np.unique(note)), pitches=len(keys),
                shape=shape.clip(-49,1).round(3).tolist(), trust=trust.round(4).tolist(),
                beta=beta.round(4).tolist())


def learn(audio, sr, style):
    obs = observations(audio,sr,style)
    return fit(*obs) if obs is not None else None


class AcousticResponse:
    """Project the current receiver toward its measured envelope before gesture colour."""

    def __init__(self, profile, clarity, neutral):
        if profile.get("version") != 1:
            raise ValueError("Unknown acoustic profile")
        def table(name,n,lo,hi):
            x = torch.tensor(profile[name],dtype=torch.float32)
            if x.shape!=(n,PARTS) or not torch.all((x>=lo)&(x<=hi)):
                raise ValueError("Invalid acoustic table")
            return x
        self.body = table("shape",len(GRID),-49,1)
        self.trust = table("trust",len(GRID),0,1)
        self.beta = table("beta",3,-7,7)
        self.state = clarity.state
        self.touch = ContextVar('acoustic_velocity', default=94)
        if not np.isfinite(neutral):
            raise ValueError("Invalid neutral drive")
        self.neutral = neutral

    def __call__(self, module, args, output):
        ctx = self.state.get()
        if ctx is None or ctx[1] is None:
            return output
        prefix, hz = ctx
        amp,h,noise = output
        if h.shape[-1]<PARTS or h.shape[1]<=prefix:
            return output
        order = h[:,:,:PARTS]
        pitch = 69+12*torch.log2(hz.clamp_min(1.)/440.)
        # A vibrato crosses table boundaries. Follow its centre rather than
        # creating fast extra colour modulation. No key-event lookahead.
        series = pitch.transpose(1,2)
        padded = torch.nn.functional.pad(series, (12,0), mode="replicate")
        pitch = torch.nn.functional.avg_pool1d(padded,13,stride=1).transpose(1,2)
        index = (pitch-GRID[0]).clamp(0,len(GRID)-1)
        k = index.long().squeeze(-1).clamp(max=len(GRID)-2)
        def interp(x):
            return torch.lerp(x[k],x[k+1],index-k[...,None])
        trust = interp(self.trust)
        trust *= (pitch>=GRID[0]) & (pitch<=GRID[-1])
        t = ((torch.arange(h.shape[1],dtype=h.dtype)-prefix)/FPS)[None,:,None]
        touch = max(-1.,min(1.,(self.touch.get()-94.)/55.))
        force = ((args[1]-self.neutral)/.48+.45*touch).clamp(-1,1)
        target = (interp(self.body)+force*self.beta[0]+torch.exp(-t.clamp_min(0.)/.065)*self.beta[1]
                  +(1.-torch.exp(-(t-.12).clamp_min(0.)/.32))*self.beta[2])
        measured = order/order.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
        diff = target - 6.0206*torch.log2(measured.clamp_min(.001))
        # Preserve the trained transient. Blend into the measured body gradually.
        blend = ((t-.012)/.046).clamp(0,1)
        strength = .72*trust*blend.square()*(3.-2.*blend)
        # Only partials with clear support in *both* spectra can be boosted.
        support = (measured/.115).clamp(0,1)*((target+39.)/20.).clamp(0,1)
        delta = diff.clamp(-8.,0.) + support*diff.clamp(0.,5.)
        gain = torch.exp2(strength*delta/6.0206)
        changed = h.clone()
        changed[:,:,:PARTS] = order*gain
        def rms(x):
            return x.norm(dim=-1,keepdim=True)/(x.sum(-1,keepdim=True)+1.e-8)
        ratio = (rms(h)+1.e-8)/(rms(changed)+1.e-8)
        return amp*ratio,changed,noise
