"""Meter accuracy, source isolation and unmodified sound at the desktop boundary."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ui.panel_audio import Meters, Tap, pitch_hz, reference
from ui.playback import Playback


def signal(rate=44100, frequency=440., seconds=.18, amplitude=.5):
    return (amplitude*np.sin(np.arange(round(rate*seconds))*2*np.pi*frequency/rate)).astype('f')


@pytest.mark.parametrize('rate,frequency', [(16000, 220), (44100, 440), (48000, 659.25)])
def test_known_tone(rate, frequency):
    meters = Meters(rate)
    x = signal(rate, frequency)
    original = x.copy()
    meters.live.push(x)
    data = meters.read()
    assert data['origin'] == 'Keys'
    assert data['peak'] == pytest.approx(-6.02, abs=.03)
    assert data['rms'] == pytest.approx(-9.03, abs=.06)
    assert data['track'][-1][1] == pytest.approx(frequency, abs=.4)
    i = np.argmax(data['bins'])
    assert data['hz'][i] - rate/4096 <= frequency <= data['hz'][i+1] + rate/4096
    np.testing.assert_array_equal(x, original)
    json.dumps(data, allow_nan=False)
    assert meters.read() is None


def test_ring_wrap_and_slow_reader():
    tap = Tap(16000)
    x = np.arange(34000, dtype='f')
    for a in range(0, len(x), 511):
        tap.push(x[a:a+511])
    end, data = tap.since(0)
    assert end == len(x)
    np.testing.assert_array_equal(data, x[-8000:])
    tap.push(x)
    np.testing.assert_array_equal(tap.since(end)[1], x[-8000:])


def test_unpitched_input_and_pause():
    assert pitch_hz(np.zeros(2048),44100) is None
    assert pitch_hz(np.random.default_rng(2).normal(size=2048),44100) is None
    meters = Meters(44100)
    meters.live.push(signal())
    assert meters.read('A')
    meters.live.push(np.zeros(12000))
    assert meters.read('A') is None
    meters.live.push(signal(seconds=.08))
    assert len(meters.read('A')['track']) == 4
    meters.live.push(signal())
    assert meters.read('B') is None
    meters.live.push(signal(frequency=220))
    assert meters.read('B')['track'][-1][1] == pytest.approx(220, abs=.3)


def test_meter_does_not_change_callback_or_recording():
    from desktop.key_pipeline import NoteAudio
    from tests.test_sound_controls import render
    from ui.bridge import QuillBridge
    from ui.performance_take import Recording
    # The offline renderer must never write to a live readout.
    b = QuillBridge()
    eng = b.engine
    eng.meters = Meters(eng.sr)
    dry = render({})
    x = np.arange(44100)/44100
    note = NoteAudio.from_samples(.1*np.cos(2*np.pi*440*x))
    y = eng.render_offline([(0.,'ctl',60,81,note,-1),(.45,'off',60)],.9)
    assert eng.meters.read() is None
    np.testing.assert_allclose(y,dry,atol=1e-7,rtol=0)
    eng.recording = Recording(eng.sr, seconds=1)
    eng._stream_samples = 0
    buf = np.ones((256,2),'f')
    eng._audio_callback(buf,256,None,None)
    assert eng.meters.live.end == 256
    np.testing.assert_array_equal(buf[:,0],buf[:,1])
    np.testing.assert_array_equal(eng.meters.live.since(0)[1],buf[:,0])


def test_queued_wav_measured_after_monitor(monkeypatch):
    class End(Exception):
        pass
    output = []
    def stream(**kw):
        def start():
            while True:
                x = np.zeros((256,1),'f')
                try:
                    kw['callback'](x,256,None,None)
                except End:
                    output.append(x[:,0])
                    break
                output.append(x[:,0])
        return SimpleNamespace(start=start,close=lambda:None)
    monkeypatch.setitem(sys.modules,'sounddevice', SimpleNamespace(
        OutputStream=stream,stop=lambda:None,CallbackStop=End))
    a = signal(rate=48000)
    before = a.copy()
    mon = SimpleNamespace(meters=Meters(44100),_stream=object(),monitor_gain=.5)
    player = Playback()
    assert player.play(1,a,48000,monitor=mon)
    data = mon.meters.read()
    assert data['origin'] == 'Playback'
    assert data['peak'] == pytest.approx(-12.04,abs=.02)
    assert data['track'][-1][1] == pytest.approx(440,abs=.5)
    np.testing.assert_array_equal(np.concatenate(output)[:len(a)],before*.5)
    np.testing.assert_array_equal(a,before)
    player.stop()


def test_capture_profile_tracks_harmonic_energy(tmp_path):
    path = tmp_path/'test.npz'
    np.savez(path,H_env=np.array([[1.,.25],[.25,.0625]]))
    b = SimpleNamespace(_default_path=path)
    data = reference(b,'tone:__default__')
    assert data['bars'] == [0.,-6.02]
    assert data['envelope'] == [0.,-6.02]
    np.savez(path,H_env=np.zeros((4,32)))
    assert reference(b,'tone:__default__') is None
