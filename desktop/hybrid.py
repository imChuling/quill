"""Experimental live instrument. All analysis, table construction and filtering
run off the audio callback. One Note object owns both attack and continuation.
"""
import hashlib
import io

import numpy as np
from scipy.signal import iirpeak, lfilter

from desktop.hybrid_capture import METHOD, QUANTILES
from desktop.phrase import next_valid_row as next_valid_row
from desktop.performance import matched_gesture, MatchedGesture
from synth.noise import synth_noise


def load(key, sr):
    from desktop.match import model_info
    from neural.neural_take import USER_DDSP_DIR

    meta = model_info(key)
    if meta.get("method") != METHOD:
        return None
    data = (USER_DDSP_DIR / (key[5:] + ".npz")).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["profile_sha256"]:
        raise ValueError("Hybrid timbre profile changed. Restore the original asset.")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return Body(dict(arrays), sr)


def receiving_depth(depth, distribution, target):
    """Shrink the within-class quantile estimate for short recordings.

    A transfer must never turn a slur into a re-attack just because the
    receiving take contains many detached notes (writing sample §7.4).
    """
    if len(distribution) < 5 or not len(target):
        return depth
    rank = (np.count_nonzero(distribution < depth)+.5*np.count_nonzero(distribution == depth))/len(distribution)
    mapped = np.interp(rank, QUANTILES, target)
    blend = .65 * min(1., (len(distribution)-4)/12.)
    proposed = depth + blend*np.clip(mapped-depth, -12, 12)
    return float(np.clip(proposed, 10.1, 30) if depth>10 else np.clip(proposed, 0, 10))


def phrasing_pitch(player, pitch, label, strength, ctl):
    from scipy.ndimage import gaussian_filter1d
    from neural.vibrato_retime import prepare_live_loop

    cents = player.fine_pitch.get(player.row)
    if label == 2 or cents is None:
        return ctl
    base = 440*2**((pitch-69)/12)
    n, fps = len(ctl[0]), ctl[2]
    t = np.arange(n)/fps
    vib = label == 1 and player.row in player.motion
    if vib:
        # Remove drift without warping the period.
        v = cents-gaussian_filter1d(cents, .078*250)
    else:
        v = gaussian_filter1d(cents, .046*250)
    v = np.interp(t*250,np.arange(len(v)),v)
    v *= np.minimum(1., t/.018)
    limit = 35 if vib else 50
    if not vib:
        # A held key must not freeze the pitch of a donor's release.
        length = len(cents)/250
        v *= np.clip((.87*length-t)/min(.08,.32*length),0,1)
    hz = base*np.exp2(np.clip(v*strength,-limit,limit)/1200)
    loop = None
    if vib:
        hz, loop = prepare_live_loop(hz, base, fps)
    if loop is None:
        hz = base+(hz-base)*np.minimum(1.,(n-1-np.arange(n))/(.045*fps))
        loop = np.zeros(1)
    return (hz, *ctl[1:5], loop, *ctl[6:])


class HybridGesture(MatchedGesture):
    def shape(self, y, sr, fps):
        from analysis.connection import level_db
        measured, t = level_db(y,sr)
        desired = np.interp(t*fps,np.arange(len(self.db)),self.db)
        # Reduce model-dependent compression of the source envelope, retaining
        # some of the decoder's unpredicted motion. Never lift a quiet attack.
        correction = .75*(desired-20-measured)+.25*.36*desired
        correction = np.clip(correction,-15,np.minimum(8,t*140))
        correction = np.convolve(np.pad(correction,1,mode="edge"),[.2,.6,.2],"valid")
        return y * 10**(np.interp(np.arange(len(y))/sr,t,correction)/20)


def articulation(player, strength, previous, now, ctl, body):
    """Separate position of a transition from its receiving-instrument depth."""
    original = matched_gesture(player, strength, previous, now, ctl)
    g = HybridGesture(**vars(original))
    phrase, row = player.phrase, player.row
    interval = now-player.key_history[2] if player.key_history and previous >= 0 else .42
    g.join = .020
    g.restrike = 1. if previous < 0 else .08
    g.depth = None
    if previous >= 0 and row in phrase.edges:
        depth, rise, prior = phrase.edges[row]
        target = receiving_depth(depth, phrase.distribution, body.data["depths"]) if body.adapt else depth
        g.depth = target
        g.restrike = float(np.clip((target-3)/16,0,1))*min(1.,strength)
        g.join = .029 - .017*g.restrike
        # Key-up and the next onset cannot be known in advance. Align the
        # measured rising edge to the end of the outgoing key's crossfade.
        t = np.arange(len(g.db))/ctl[2]
        scale = np.clip(interval/.42,.5,1.)
        bottom, times, relative = phrase.recoveries[row]
        position = np.maximum(0,t-g.join-.007)/scale
        recovered = np.interp(position, times-bottom, relative)
        expected = depth + .5*(phrase.accents[row]-prior)
        # Keep the shape of the observed return, including a second attack.
        if expected > 2:
            fraction = np.clip(-recovered / expected, 0, 1)
        else:
            fraction = np.maximum(0, 1-position/(2*rise))
        # The 20 ms measurement window smooths fast dips. Retain a short
        # floor for a re-attack while keeping a quiet legato entry open.
        if target > 10:
            fraction = np.maximum(fraction, np.clip((.016-position)/.010,0,1))
        desired = np.clip(target+.5*(phrase.accents[row]-prior),0,30)
        edge = (phrase.accents[row]-desired*fraction)*strength
        width = np.clip(2.2*rise*scale,.035,.12)
        wet = np.clip((width+.026-t)/.028,0,1)
        g.db = np.clip(g.db*(1-wet)+edge*wet,-34,8)
    # Follow the donor's outgoing energy on a long hold. A detached
    # recording can fall away, but the key is always released by MIDI.
    m, ref = player.bank.meta[row], player.bank.reference
    dur = m["dur"]
    samples = np.arange(len(g.db))/ctl[2]
    at = np.linspace(.72,.96,12)*dur + m["t_on"]
    ending = np.interp((at-ref.level_start)/ref.level_hop,
                       np.arange(len(ref.levels)),ref.levels)-m["level_db"]
    drop = np.clip(-np.median(ending[-4:]),0,16)
    short = np.clip((.45-dur)/.27,0,1)
    length = max(dur, np.clip(interval,.18,.58))
    decay = np.clip((samples-.64*length)/max(.055,.4*length),0,1)
    g.db = np.clip(g.db-strength*(.55*drop+2.*short)*decay**2*(3-2*decay),-34,8)
    # Additional channels belong to the spectral layer only. No absolute
    # spectrum, source f0 or donor audio enters the receiving instrument.
    g.brightness = np.clip(ctl[3]+.43*g.db,-8,5)
    g.noisiness = np.clip(ctl[4],.4,2.5)
    return g


class Body:
    def __init__(self, data, sr):
        self.data, self.sr = data, sr
        self.adapt = False  # Study-only. Short take quantiles can worsen depth transfer.
        self.k = np.arange(1, data["spectrum"].shape[1]+1)
        # A parallel bank of stable, lightly damped modes. Their frequencies
        # stay fixed as the played fundamental changes. Q is a design prior.
        self.modes = [iirpeak(f, 7., fs=sr) for f in data["modes"] if 0 < f < .43*sr]
        envelope = data["noise"].copy()
        envelope[(data["bands"]<850)|(data["bands"]>11500)] = 0
        # Discard finite-STFT boundary frames before normalizing.
        noise = synth_noise(envelope[:,None],sr,6*sr,centers_hz=data["bands"],seed=39)[sr:-sr]
        self.noise = np.clip(noise / max(1e-8,np.std(noise)), -5,5)
        self.distance = np.linalg.norm(data["spectrum"]-data["focus"],axis=1)

    def start(self, midi, velocity, gesture, prefix, fps):
        # Each voice is independent. No shared mutable oscillators or cursors.
        return Note(self, midi, velocity, gesture, prefix, fps)


class Note:
    def __init__(self, body, midi, velocity, gesture, prefix, fps):
        self.body, self.fps, self.prefix = body, fps, prefix
        self.attack = getattr(gesture, "restrike", 1.)
        self.bright = getattr(gesture, "brightness", np.zeros(1))
        self.air = getattr(gesture, "noisiness", np.ones(1))
        self.offset = int(getattr(gesture, "now", midi)*body.sr) % len(body.noise)
        d, k = body.data, body.k
        f = 440*2**((midi-69)/12)
        dynamic = 20*np.log10(max(velocity,1)/92)
        cost = abs(np.log2(f/d["frequency"])) + .38*body.distance + .014*abs(dynamic-d["intensity"])
        j = np.argmin(cost)
        shape = d["spectrum"][j]
        formant = np.interp(f*k, d["frequency"][j]*k, shape, right=0.)
        target = .53*shape + .32*formant + .15*d["focus"]
        # Conservative guard over the entire held-key buffer, including bends.
        target *= np.clip((min(13000,body.sr*.32)-k*f)/2300.,0,1)
        target *= 10**(np.clip(dynamic/5.,-1.,1.)*np.log2(k)/20.)
        target /= max(1e-7,np.linalg.norm(target))
        phase = np.exp(1j*d["phase"][j])
        self.detail, self.target, self.phase = d["detail"][j], target, phase
        # An onset is a per-partial change, separate from the playing envelope.
        self.onset = np.clip((d["attack"][j]+.012)/(shape+.012),.34,2.9)
        self._build(False)

    def _build(self, long):
        k = self.body.k
        detail = self.detail
        if long:
            # Decouple sustained microtexture from any periodic AM present in
            # a short training note. Equal random phases across partials retain
            # cross-partial covariance. Synthesise one non-repeating key buffer.
            rng = np.random.default_rng(self.offset)
            factors = np.exp(2j*np.pi*rng.random((5,len(detail),1)))
            texture = np.fft.ifft(np.fft.fft(detail,axis=0)*factors,axis=1)
            chunks = [detail.copy()]
            for segment in texture:
                fade = np.linspace(0,1,8)[:,None]
                chunks[-1][-8:] = (1-fade)*chunks[-1][-8:]+fade*segment[:8]
                chunks.append(segment[8:])
            detail = np.vstack(chunks)
        else:
            detail = detail[:48]
        partials = self.target*(self.phase + .70*detail)
        self.table = self._table(partials)
        self.diff = self._table(partials*self.onset)-self.table
        # Brightness affects upper partials individually with bounded gain.
        self.tilt = self._table(partials*np.minimum(1.,np.log2(k)/3), normalize=False)

    @staticmethod
    def _table(partials, normalize=True):
        if normalize:
            partials = partials/np.linalg.norm(partials,axis=1,keepdims=True).clip(min=.001)
        table = np.fft.irfft(np.pad(partials,((0,0),(1,0))),n=128,axis=1)*128/np.sqrt(2.)
        return np.ascontiguousarray(table,dtype=np.float32)

    def color(self, y, hz):
        """Add phase-locked excitation to the native DDSP voice. Use its own
        local energy, never normalize each note to a fixed output level.
        """
        from neural.ddsp import SR
        sr = self.body.sr
        x = np.arange(len(y))
        clock = x*(self.fps/sr)
        inst = np.interp(clock-.5,np.arange(len(hz)),hz)
        phase = (np.cumsum(inst)/sr + hz[0]*(1/SR-1/sr))%1*128
        i = phase.astype(np.intp)
        a = phase-i
        u = np.maximum(0, clock-self.prefix)
        if u[-1] > len(self.table)-1 and len(self.table)==48:
            # Only the sustain worker pays for long-key microtexture.
            self._build(True)
        n = len(self.table)-1
        # Reflect only fine fluctuations. Never repeat the attack or the
        # source note's rise, fall, pitch, or articulation sequence.
        index = n-abs(u%(2*n)-n)
        j = np.clip(index.astype(np.intp),0,n-1)
        w = index-j

        def wave(table):
            def at(row):
                return table[row,i]*(1-a)+table[row,(i+1)%128]*a
            return (1-w)*at(j) + w*at(j+1)

        decay = self.attack*np.exp(-u/(.044*self.fps))
        tilt = np.interp(u,np.arange(len(self.bright)),self.bright)
        excitation = wave(self.table)+decay*wave(self.diff)+(10**(tilt/20)-1)*wave(self.tilt)
        air = np.interp(u,np.arange(len(self.air)),self.air)
        noise = self.body.noise[(self.offset+x)%len(self.body.noise)]
        excitation += noise * (.028 + .092*decay) * np.sqrt(air)
        r = round(.005*sr)
        power = np.cumsum(np.r_[0.,np.pad(y.astype(float)**2,(r,r-1),mode="reflect")])
        env = np.sqrt(np.maximum(0,(power[2*r:]-power[:-2*r])/(2*r)))
        signal = excitation*env
        result = .25*y + .75*signal
        for b,a_filter in self.body.modes:
            result += .22*lfilter(b,a_filter,signal)
        return result.astype(np.float32)
