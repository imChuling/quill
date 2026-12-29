"""Read-only desktop measurements. Audio callbacks only copy into one-writer rings."""
from collections import deque

import numpy as np


class Tap:
    """One source, one rate, mono or first output channel. Never wait on the UI."""

    def __init__(self, rate):
        self.rate = int(rate)
        self.samples = np.zeros(max(self.rate, 8192), np.float32)
        self.end = 0

    def push(self, block):
        n = len(block)
        if not n:
            return
        end = self.end + n
        n = min(n, len(self.samples))
        pos = (end - n) % len(self.samples)
        a = min(n, len(self.samples) - pos)
        self.samples[pos:pos+a] = block[len(block)-n:len(block)-n+a]
        if a < n:
            self.samples[:n-a] = block[-(n-a):]
        self.end = end

    def since(self, start):
        # Only read the newest half. A slow reader can drop frames without
        # blocking the audio thread or ever touching a live output buffer.
        end = self.end
        capacity = len(self.samples)
        start = max(start, end - capacity // 2)
        i, n = start % capacity, end - start
        if n <= 0:
            return end, np.empty(0, np.float32)
        if i + n <= capacity:
            x = self.samples[i:i+n].copy()
        else:
            x = np.concatenate((self.samples[i:], self.samples[:i+n-capacity]))
        if self.end - start > capacity:
            return end, np.empty(0, np.float32)
        return end, x


def db(amplitude):
    return round(20 * np.log10(max(1e-5, float(amplitude))), 2)


def pitch_hz(signal, rate):
    """Short-window periodicity estimate for display, independent of capture."""
    x = signal.astype(float)
    x -= x.mean()
    if np.max(np.abs(x)) < 1e-4:
        return None
    lo, hi = max(2, int(rate / 1650)), min(len(x)//2, int(rate / 55))
    if hi <= lo:
        return None
    power = np.abs(np.fft.rfft(x, n=2*len(x)))**2
    corr = np.fft.irfft(power)[:hi+1]
    e = np.r_[0., np.cumsum(x*x)]
    lags = np.arange(hi+1)
    score = 2*corr / (e[len(x)-lags]+e[-1]-e[lags]+1e-12)
    peaks = np.flatnonzero((score[1:-1] >= score[:-2]) & (score[1:-1] > score[2:])) + 1
    peaks = peaks[peaks >= lo]
    if not len(peaks):
        return None
    usable = peaks[score[peaks] >= max(.78, .94 * np.max(score[peaks]))]
    if not len(usable):
        return None
    k = usable[0]
    l, c, r = score[k-1:k+2]
    offset = (r-l) / max(1e-12, 2*(2*c-l-r))
    return round(float(rate / (k + offset)), 2)


class Readout:
    """Called only from the WebView worker. Keep 2 seconds at 50 points/s."""

    def __init__(self, tap):
        self.tap = tap
        self.cursor = tap.end
        self.rate = tap.rate
        self.step = max(1, round(self.rate*.02))
        self.width = 4096
        self.window = np.hanning(self.width)
        self.x = np.zeros(self.width, np.float32)
        self.tail = np.empty(0, np.float32)
        self.track = deque(maxlen=100)
        self.active = False
        self.silent = 0
        self.edges = np.unique(np.rint(np.geomspace(max(1, 40*self.width/self.rate),
                               min(self.width//2, 16000*self.width/self.rate), 101)).astype(int))

    def read(self):
        end, chunk = self.tap.since(self.cursor)
        if not len(chunk):
            return None
        if end - self.cursor != len(chunk):
            self.__init__(self.tap)
        self.cursor = end
        np.nan_to_num(chunk, copy=False, posinf=0., neginf=0.)
        peak = float(np.max(np.abs(chunk)))
        if peak < 1e-5:
            self.silent += len(chunk)
            if self.silent >= self.rate // 4:
                if self.track:
                    self.track.clear()
                    self.x.fill(0.)
                    self.tail = np.empty(0, np.float32)
                self.active = False
                return None
            if not self.track:
                return None
        else:
            self.silent = 0
        self.active = peak >= 1e-5
        data = np.concatenate((self.tail, chunk))
        used = len(data)//self.step*self.step
        self.tail = data[used:].copy()
        for frame in data[:used].reshape(-1, self.step):
            self.x[:-self.step] = self.x[self.step:]
            self.x[-self.step:] = frame
            rms = db(np.sqrt(np.mean(frame*frame)))
            hz = pitch_hz(self.x[-min(self.width, 3*self.step):], self.rate) if rms > -70 else None
            self.track.append([rms, hz])
        if not self.active:
            return None
        fft = np.abs(np.fft.rfft(self.x*self.window)) * (2/self.window.sum())
        bands = np.maximum.reduceat(fft, self.edges)[:-1]
        return dict(peak=db(peak), rms=db(np.sqrt(np.mean(chunk*chunk))),
                    bins=np.round(20*np.log10(np.maximum(bands, 1e-5)), 1).tolist(),
                    high=float(self.edges[-1]*self.rate/self.width),
                    hz=np.round(self.edges[:-1]*self.rate/self.width, 1).tolist(),
                    track=list(self.track))


class Meters:
    def __init__(self, rate):
        self.live = Tap(rate)
        self.player = None
        self.epoch = None
        self._keys = Readout(self.live)
        self._roll = None

    def new_player(self, rate):
        # Construct before the stream starts, never inside the audio callback.
        self.player = Tap(rate)
        return self.player

    def read(self, epoch=None):
        player = self.player
        if self.epoch is not None and self.epoch != epoch:
            self._keys = Readout(self.live)
            self._roll = Readout(player) if player else None
        self.epoch = epoch
        if player is None:
            self._roll = None
        elif self._roll is None or self._roll.tap is not player:
            self._roll = Readout(player)
            self._roll.cursor = 0
        keys = self._keys.read()
        roll = self._roll.read() if self._roll else None
        if keys and (not roll or keys['peak'] >= roll['peak']):
            return dict(keys, origin='Keys')
        return dict(roll, origin='Playback') if roll else None


def reference(bridge, key):
    """A loaded timbre's harmonics. No retrieval, voice creation or noise synthesis."""
    def result(row, label, envelope=None):
        row = np.maximum(0, np.asarray(row, float).reshape(-1)[:36])
        if not len(row) or not np.isfinite(row).all() or row.max() <= 0:
            return None
        bars = 20*np.log10(np.maximum(row/row.max(), 1e-4))
        return dict(label=label, bars=bars.round(2).tolist(), envelope=envelope)

    if not isinstance(key, str):
        return None
    if key.startswith(('ddsp:', 'tone:')):
        name = key[5:]
        path = bridge._default_path if key == 'tone:__default__' else bridge._tone_path(name)
        if path and path.is_file():
            with np.load(path, allow_pickle=False) as snap:
                h = np.maximum(0., snap['H_env'].astype(float))
                if h.ndim == 2 and h.size and np.isfinite(h).all():
                    energy = h.sum(axis=0)
                    ix = np.linspace(0, len(energy)-1, min(128, len(energy)), dtype=int)
                    env = 10*np.log10(np.maximum(energy[ix]/max(energy.max(),1e-12),1e-8))
                    return result(np.sqrt(h.max(axis=1)), 'Capture', env.round(2).tolist())
        return None
    voice = getattr(bridge, '_trained', None)
    if not voice:
        spectrum = getattr(bridge.engine.instrument, 'H_steady', None)
        return result(spectrum, 'Preview') if spectrum is not None else None
    if voice.key != key:
        return None
    # Only the unhooked built-in decoder, on the bridge worker, in eval mode.
    # Skip personalized models so gesture hooks never run for a display.
    dec = voice.model.dec
    if dec.training or dec._forward_hooks or dec._forward_pre_hooks:
        return None
    import torch
    with torch.inference_mode():
        f = torch.full((1, 96, 1), 440.)
        _, dist, _ = dec(f, torch.full_like(f, .2))
        return result(dist[0, -1].cpu().numpy(), 'A4 model')
