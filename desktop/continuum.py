"""Receiver-side pitch, effort and articulation response for Native DDSP.

A compact population prior is used only at capture. Live inference reads
one receiver's calibrated table and the current key's relative controls.
"""
from pathlib import Path

import numpy as np
import torch

from desktop.acoustics import FPS, GRID, PARTS, observations
from desktop.span import OFFSET

DIMS = 6


def controls(note, pitch, age, level):
    """Separate the overall effort of a note from motion within it."""
    _, ids = np.unique(note, return_inverse=True)
    _, group = np.unique(pitch, return_inverse=True)
    duration = np.bincount(ids)
    means = np.bincount(ids, weights=level) / duration
    weights = 1. / duration[ids]
    centre = np.bincount(group, weights=means[ids]*weights)/np.bincount(group, weights=weights)
    effort = np.clip((means[ids]-centre[group])/9., -1., 1.)
    contour = np.clip((level-means[ids])/8., -1., 1.)
    attack = np.exp(-age/.072)
    late = 1.-np.exp(-np.maximum(age-.14, 0.)/.35)
    return np.stack([effort, contour, attack, late, effort*attack, contour*attack], -1)


def descriptors(keys, shape):
    """Descriptors of receiver timbre and register, independent of donor."""
    k = keys[:,None]
    before = np.pad(shape, ((0,0),(1,1)), mode='edge')
    avg = shape[:,:8].mean(1,keepdims=True)
    odd = shape[:,:8:2].mean(1,keepdims=True)
    axis = [
        (k-60.)/17., (OFFSET-31.)/19., (k+OFFSET-90.)/24.,
        (shape+22.)/14., (avg+20.)/10., (shape-avg)/12.,
        (before[:,:-2]-shape)/16., (before[:,2:]-shape)/16.,
        (shape[:,:1]+5.)/7., (avg-odd)/6.,
    ]
    return np.stack(np.broadcast_arrays(*axis),-1).clip(-4.,4.)


def grouped(keys, pitch, db, weight, movement):
    """Note-balanced pitch centres and reliable within-pitch residuals."""
    matrix = (pitch[None,:] == keys[:,None]).astype(float)
    mass = matrix @ weight
    centre = (matrix @ (db*weight))/mass.clip(min=1.e-7)
    avg = np.einsum('gi,ih,ij->ghj',matrix,weight,movement, optimize=True)
    avg /= mass[:,:,None].clip(min=1.e-7)
    centre[mass<.01] = -50.
    idx = np.searchsorted(keys,pitch)
    x = movement[:,None,:]-avg[idx]
    y = db-centre[idx]
    return mass, centre, avg, x, y


def coefficients(keys, shape, path):
    dims = [(24,10),(24,),(16,24),(16,),(DIMS,16),(DIMS,)]
    with np.load(path, allow_pickle=False) as z:
        params = [z[f'w{i}'] for i in range(len(dims))]
    if any(a.shape!=s or not np.isfinite(a).all() or np.abs(a).max()>20
           for a,s in zip(params,dims)):
        raise ValueError("Invalid receiver dynamics prior")
    x = descriptors(keys,shape)
    for w,b in zip(params[::2],params[1::2]):
        x = x @ w.T + b
        if x.shape[-1] != DIMS:
            x = np.tanh(x)
    return 6.*np.tanh(x)



def learn(audio, sr, style, span, path):
    """Estimate a single pitch surface for both sampled and missing notes."""
    if not span or not Path(path).is_file():
        return None
    obs = observations(audio, sr, style)
    if obs is None:
        return None
    note, pitch, age, level, weight, db = obs
    pitch = np.rint(pitch)
    keys = np.unique(pitch)
    if len(keys)<3 or len(np.unique(note))<5:
        return None
    db = np.maximum(db,-50.)
    movement = controls(note,pitch,age,level)
    mass, centre, avg, x, y = grouped(keys,pitch,db,weight,movement)
    distance = GRID[:,None]-keys
    # Combine the spectral prediction with measured partials by reliability.
    local = np.exp(-.5*(distance/.60)**2)
    count = local @ mass
    predicted = np.asarray(span["shape"])
    measured = (local @ (mass*centre))/count.clip(min=.001)
    gap = abs(distance).min(1)
    blend = count/(count+.32) * np.exp(-.5*(gap[:,None]/.44)**2)
    body = predicted + blend*(measured-predicted)
    prior = coefficients(GRID,body,path)
    # Estimate a regularized residual slope per partial. Each note has
    # roughly the same weight. Repeated evidence is needed to override the prior.
    ids = (pitch-GRID[0]).astype(int).clip(0,len(GRID)-1)
    residual = y - (prior[ids]*x).sum(2)
    precision = np.einsum('nki,nkj,nk->kij',x,x,weight) + np.diag([4.,5.,3.,4.,6.,6.])
    score = np.einsum('nki,nk,nk->ki',x,weight,residual.clip(-9.,9.))
    correction = np.linalg.solve(precision, score[...,None])[...,0]
    beta = (prior + correction[None,:,:]).clip(-7.,7.)
    # Offset the learned motion by the local mean so playing a typical
    # captured note does not add the onset and decay twice.
    weights = np.exp(-.5*(distance/3.5)**2)
    ref = np.einsum('gn,nh,nhj->ghj',weights,mass,avg,optimize=True)
    ref /= (weights @ mass)[:,:,None].clip(min=.01)
    # The MIDI dynamics proxy is less reliable when extrapolating. Keep
    # the neutral span prior intact there, and retain relative motion.
    beta *= (.27+.51*blend[:,:,None])
    body = body - (ref*beta).sum(-1)
    support = np.minimum(1.,mass.sum(0)/2.) * np.exp(-.5*(gap[:,None]/11.)**2)
    support *= np.clip((69+12*np.log2(7300/440)-GRID[:,None]-OFFSET)/2.,0.,1.)
    return dict(version=1, body=body.clip(-54,6).round(3).tolist(),
                trust=support.round(4).tolist(), beta=beta.round(3).tolist())


class Continuum:
    """Causal receiver response. Both attack and sustain share this mapping."""

    def __init__(self, profile, span):
        if profile.get('version') != 1:
            raise ValueError("Unknown continuous response")
        def table(name, lo, hi, extra=()):
            x = torch.tensor(profile[name], dtype=torch.float32)
            if x.shape!=(len(GRID),PARTS,*extra) or not torch.all((x>=lo)&(x<=hi)):
                raise ValueError("Invalid continuous response")
            return x
        self.surface = torch.cat([table('body',-54,6)[...,None],table('trust',0,1)[...,None],
                                  table('beta',-7,7,(DIMS,))],2)
        self.span = span
        self.contrast = None
        self.motion = 1.
        self.actions = None
        self.force = None
        self.local_response = None
        # Existing Excitation controls broad spectral tilt. Use only the
        # residual shape of the receiver’s response for colour gestures.
        axis = torch.log2(torch.arange(1, PARTS+1, dtype=torch.float32))
        axis = axis - axis.mean()
        self.axis = axis/axis.norm()

    def __call__(self, module, args, output):
        current = self.span.key.get()
        ac = self.span.acoustic
        ctx = ac.state.get()
        if ctx is None or ctx[1] is None or current is None or not GRID[0]<=current<=GRID[-1]:
            return output
        prefix, hz = ctx
        amp,h,noise = output
        if h.shape[-1]<PARTS or h.shape[1]<=prefix:
            return output
        # Smooth changes of pitch and pressure with a trailing window. No
        # future notes or estimates of the key-up time enter the lookup.
        def smooth(a):
            z = torch.nn.functional.pad(a.transpose(1,2),(6,0),mode='replicate')
            return torch.nn.functional.avg_pool1d(z,7,stride=1).transpose(1,2)
        n = h.shape[1]-prefix
        where = slice(prefix,None)
        pitch = 69+12*torch.log2(hz[:,where].clamp_min(1.)/440.)
        dev = smooth(pitch)-current
        position = current + dev*(.18+.82*(dev.abs()/2.).clamp(0.,1.))
        pos = (position-GRID[0]).clamp(0.,len(GRID)-1).squeeze(-1)
        left = pos.long().clamp(max=len(GRID)-2)
        mix = (pos-left)[...,None,None]
        table = torch.lerp(self.surface[left], self.surface[left+1],mix)
        body, support, loud, within, early, held, accent, attack_level = table.unbind(-1)
        age = (torch.arange(n,dtype=h.dtype)/FPS)[None,:,None]
        strike = torch.exp(-age/.072)
        sustain = 1.-torch.exp(-(age-.14).clamp_min(0.)/.35)
        # Velocity is a relative proxy for excitation, not physical force.
        effort = float(np.tanh(40.*np.log10(max(1.,ac.touch.get())/94.)/9.))
        force = self.force.get() if self.force is not None else None
        if force is not None:
            # Evaluate this receiver's measured per-partial touch slopes at
            # the evolving effort. Leave headroom for the player's velocity.
            change = smooth(force[:n].view(1, n, 1))
            effort = (effort + .68 * change * (1. - .45 * abs(effort))).clamp(-1., 1.)
        pressure = torch.tanh(smooth(args[1][:,where]-ac.neutral)/.63)
        if force is not None and self.local_response is not None and self.local_response.get():
            from desktop.local_drive import respond
            pressure = respond(change, pressure, support, early, held)
        dynamic = (.65*effort*(loud+strike*accent)+pressure*(within+strike*attack_level)
                   +early*strike+held*sustain)
        gesture = None
        action = self.actions.get() if self.actions is not None else None
        if action is not None and action[1] == prefix and action[0].shape[1] >= n:
            c, air, weight = action[0][:,:n]
            # Use only the scaled, note-relative motion from the original
            # performance. Diffuse breath/friction cannot brighten the tone.
            gesture = (c/.30).clamp(-1.,1.)*weight*(1.-(air/.35).clamp(0.,1.))
            gesture = smooth(gesture.view(1,n,1))
            response = within+strike*attack_level
            residual = response-response.mean(-1, keepdim=True)
            residual = residual-(residual*self.axis).sum(-1,keepdim=True)*self.axis
            dynamic = dynamic+.42*gesture*residual.clamp(-2.5,2.5)
        if self.contrast is not None:
            paired = self.contrast(left, mix, effort, pressure, strike, sustain, gesture, self.axis)
            # In weak partials the original pressure dependence is noisy.
            # Let measured touch and the rate of change shape those bands
            # without pushing the spectral envelope towards the noise floor.
            dynamic = .10*dynamic + .90*paired
            dynamic = dynamic * (.55 + .45*((body+36.)/17.).clamp(0., 1.))
        from desktop.phase_response import apply as apply_phase
        dynamic = apply_phase(dynamic, body, support)
        target = body + self.motion*dynamic.clamp(-8.,8.)
        partial = h[:,where,:PARTS]
        unit = partial/partial.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
        diff = target - 6.0206*torch.log2(unit.clamp_min(.001))
        # Give the native attack room and do not restore suppressed partials.
        u = ((age-.010)/.046).clamp(0.,1.)
        weight = .90*support*u.square()*(3.-2.*u)
        if self.contrast is not None:
            # Anchor to the measured partials where the receiver has support.
            weight = weight * (1. + .09*support)
        confidence = ((target+44.)/18.).clamp(.15,1.)
        correction = diff.clamp(-12.,0.) + confidence*diff.clamp(0.,10.)
        changed = h.clone()
        changed[:,where,:PARTS] = partial*torch.exp2(weight*correction/6.0206)
        def rms(x):
            return x.norm(dim=-1,keepdim=True)/(x.sum(-1,keepdim=True)+1.e-8)
        ratio = (rms(h)+1.e-8)/(rms(changed)+1.e-8)
        return amp*ratio,changed,noise

