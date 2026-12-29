"""Derive timbre statistics from one frozen take, before returning to the keyboard.

An asset has no waveform, source melody or ordered sequence of articulations.
The optional connection calibration contains distribution summaries only.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from analysis.connection import boundary_dips

METHOD = "hybrid-v1"
PARTIALS = 32
FRAMES = 96
QUANTILES = np.linspace(0., 1., 11)


def _body(x, sr, track, hop, row):
    """Estimate pitch-normalized complex partials over six local periods."""
    duration = row["dur"]
    t = np.arange(.012, min(.9*duration, 1.4), .004)
    hz = np.interp(row["t_on"] + t, np.arange(len(track))*hop, track)
    voiced = np.isfinite(hz) & (hz > 85) & (hz < 1600)
    if voiced.sum() < 20 or voiced.mean() < .65:
        return None
    ref = np.median(hz[voiced])
    steady = voiced & (np.abs(np.log2(np.maximum(hz, 1)/ref)) < .085)
    if steady.sum() < 20 or steady.mean() < .6:
        return None
    t, hz = t[steady], hz[steady]
    cycles = np.arange(-288, 288) / 96
    u = (row["t_on"] + t[:, None] + cycles / hz[:, None]) * sr
    i = np.clip(u.astype(int), 0, len(x)-2)
    a = x[i] + (x[i+1]-x[i]) * (u-i).clip(0, 1)
    if np.max(abs(a)) < 1e-5:
        return None
    k = np.arange(1, PARTIALS+1)
    fft = np.fft.rfft(a * np.hanning(len(cycles)), axis=1)
    c = fft[:, k*6]
    c[:, k*ref > min(.44*sr, 12500)] = 0
    c /= np.linalg.norm(c, axis=1, keepdims=True).clip(min=1e-8)
    if np.median(abs(c[:, 0])) < .17:
        return None
    # Remove the fundamental phase from each frame before any averaging.
    c *= np.exp(-1j*(np.angle(c[:, :1])*k + np.pi/2))
    c = gaussian_filter1d(c, 1.1, axis=0)
    c /= np.linalg.norm(c, axis=1, keepdims=True).clip(min=.2)
    inside = (t > .2*duration) & (t < .8*duration)
    body = c[inside] if inside.sum() >= 12 else c
    profile = np.sqrt(np.mean(abs(body)**2, axis=0))
    phase = np.angle(body.mean(0))
    onset = np.sqrt(np.mean(abs(c[:min(12, len(c)//4)])**2, axis=0))
    # Keep rapid fluctuations only, stripping slow level and phoneme changes.
    detail = (body - gaussian_filter1d(body, 10., axis=0)) / np.maximum(profile, .015)
    detail /= np.maximum(1., abs(detail)/1.75)
    phase_offset = np.arange(FRAMES) % (2*len(body)-2)
    j = np.minimum(phase_offset, 2*len(body)-2-phase_offset)
    return ref, profile, phase, onset, detail[j], row["level_db"]


def analyze(audio, rate, track, hop, rows, snapshot):
    x = np.asarray(audio, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Hybrid needs a finite mono capture.")
    center = np.median([r["level_db"] for r in rows])
    usable = [r for r in rows if r["dur"] >= .115 and r["level_db"] > center-21]
    measurements = []
    for r in usable[::max(1, (len(usable)+63)//64)]:
        item = _body(x, rate, track, hop, r)
        if item is not None:
            measurements.append(item)
    if not measurements:
        raise ValueError("No reliable pitched body for Hybrid. Try a clean held note.")
    spans = [(r["t_on"], r["t_on"]+r["dur"]) for r in rows]
    depths = boundary_dips(x, rate, spans)
    valid = [i for i, (a,b) in enumerate(zip(rows, rows[1:]))
             if b["note_idx"] == a["note_idx"]+1 and b["t_on"]-a["t_on"]-a["dur"] < .35
             and min(a["level_db"], b["level_db"]) > center-21 and np.isfinite(depths[i])]
    # The receiving instrument contributes a range, never the positions.
    calibration = np.quantile(depths[valid], QUANTILES).clip(0, 36) if len(valid)>=5 else np.zeros(0)
    hz, spectra, phase, attack, detail, levels = map(np.asarray, zip(*measurements))
    h = np.asarray(snapshot["H_env"], float)[:PARTIALS]
    focus = np.linalg.norm(h, axis=1)
    focus /= max(1e-9, np.linalg.norm(focus))
    # Binned spectral envelope over all reliable notes. Peak frequencies
    # inform damped resonators, not a measured instrument impulse response.
    freq = (hz[:,None]*np.arange(1,PARTIALS+1)).flatten()
    amp = spectra.flatten()
    grid = np.arange(450., 7100., 75.)
    smooth = np.array([np.average(amp, weights=np.exp(-.5*((freq-f)/175.)**2)+1e-12) for f in grid])
    residual = smooth / np.maximum(gaussian_filter1d(smooth, 6), .001)
    peaks, _ = find_peaks(residual, prominence=.09, distance=5)
    modes = grid[peaks[np.argsort(residual[peaks])[-4:]]]
    noise = np.sqrt(np.mean(np.asarray(snapshot["N_env"],float)**2, axis=1))
    # Sort by frequency. No timestamps, note order, durations, or raw pitch tracks.
    order = np.argsort(hz)
    return dict(frequency=hz[order], spectrum=spectra[order], phase=phase[order],
                attack=attack[order], detail=detail[order].astype('complex64'),
                intensity=np.clip(levels[order]-center,-12,9), focus=focus,
                noise=noise, bands=snapshot["noise_centers_hz"], modes=modes, depths=calibration)


def relative_pitch(x, sr, row, *, measured=False):
    """Sub-bin note-relative pitch. At most 1.5 s per key, sampled at 250 Hz."""
    midi, dur = row["midi"], row["dur"]
    period = sr / (440 * 2**((midi-69)/12))
    length = int(min(dur, 1.5)*250)
    if not sr/1700 < period < sr/82 or length < 18:
        return np.zeros(0)
    size = round(max(6*period, .034*sr))
    center = np.rint((row["t_on"]+np.arange(length)/250)*sr).astype(int)
    w = np.hanning(size)
    frames = x[(center[:,None]+np.arange(size)-size//2).clip(0,len(x)-1)]*w
    low, high = int(.935*period), int(1.07*period)+1
    n = 1 << (size+high+1).bit_length()
    def ac(z):
        return np.fft.irfft(abs(np.fft.rfft(z, n=n))**2, n=n)[..., :high+1]
    corr = ac(frames)/ac(w)
    i = np.arange(length)
    j = low+np.argmax(corr[:,low:high],axis=1)
    a,b,c = (corr[i,j+off] for off in (-1,0,1))
    valid = (b>.62*corr[:,0]) & (b>a) & (b>c) & (corr[:,0]>1e-10)
    if valid.sum()<length/2:
        return np.zeros(0)
    lag = j + np.clip(.5*(a-c)/np.minimum(a-2*b+c,-1e-15),-.5,.5)
    cents = 1200*np.log2(period/lag)
    v = np.interp(i, i[valid], cents[valid])
    if measured:
        # Keep the concert-pitch reference constant between chunks.
        return np.where(valid, cents, np.nan)
    return gaussian_filter1d(v-np.median(v[length//5:4*length//5]),1.6)


def full_pitch(x, sr, rows):
    """Ragged, gap-preserving 250 Hz pitch offset, one shared note clock."""
    lengths = [max(0, int(row["dur"]*250)) for row in rows]
    ends = np.cumsum([0, *lengths])
    values = np.full(int(ends[-1]), np.nan, dtype=np.float32)
    for begin, length, row in zip(ends, lengths, rows):
        if length < 95:
            continue
        for i in range(0, length, 375):
            # Redistribute a short remainder into a full analysis block.
            a = min(i, max(0, length-375))
            m = dict(row, t_on=row["t_on"]+a/250, dur=(length-a+.001)/250)
            z = relative_pitch(x, sr, m, measured=True)
            values[begin+i:begin+a+len(z)] = z[i-a:]
    return dict(motion67=values, motion67_offsets=ends)


def enrich(style, wav):
    """Extend a newly staged Hybrid or Native 2 behavior. Legacy arrays remain intact."""
    import json
    import soundfile as sf
    x, sr = sf.read(wav)
    with np.load(style, allow_pickle=False) as source:
        data = dict(source)
    rows = json.loads(str(data["meta"]))
    pitch = np.full((len(rows),375), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        v = relative_pitch(x,sr,row)
        pitch[i,:len(v)] = v
    from desktop.effort68 import balance
    colour = balance(x, sr, data["reference_hz"], float(data["reference_hop"]), rows)
    from desktop.crossings87 import crossings
    data["crossings87"] = crossings(x, sr, rows, data["reference_hz"], float(data["reference_hop"]))
    np.savez_compressed(style, **data, hybrid_cents=pitch, balance68=colour, **full_pitch(x,sr,rows))
