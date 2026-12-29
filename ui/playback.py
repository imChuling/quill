"""One place that starts and stops whole-buffer playback (rendered phrases, takes, the demo).

sounddevice keeps a single global stream for play() and stop(), and pywebview runs every page call in its own
thread. Two things follow. Overlapping stop() calls would free the same PortAudio stream twice, so all calls share a
lock. A render can also finish after the user has pressed Stop, so each request takes a number before the render
starts, and only the newest one may reach the output.

The page numbers its own Play and Stop calls, because their threads may arrive here out of order. Numbers are
milliseconds on the wall clock, which keeps requests from the page and from Python in one sequence.
"""

import threading
import time


class Playback:
    def __init__(self):
        self._lock = threading.RLock()
        self._stream = None
        self._newest = 0  # last Play or Stop
        self._sounding = 0  # request whose audio was last handed to the output

    def _number(self, take):
        return int(take) if take else max(self._newest + 1, int(time.time() * 1000))

    def request(self, take=None):
        """Call before rendering. Returns the number to pass to play()."""
        with self._lock:
            take = self._number(take)
            self._newest = max(self._newest, take)
            return take

    def _close_stream(self):
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.close()

    def play(self, take, audio, sr, device=None, monitor=None):
        """Start playback. Returns False if the request was stopped or replaced while it was being prepared."""
        import sounddevice as sd

        with self._lock:
            if take < self._newest:
                return False
            self._close_stream()
            if monitor is None or not hasattr(monitor, "monitor_gain") or not getattr(monitor, "_stream", None) or not hasattr(sd, "OutputStream"):
                gain = getattr(monitor, "monitor_gain", 1.)
                sd.play(audio if gain == 1. else audio * gain, sr, device=device)
            else:
                from ui.sound_controls import Monitor

                meters = getattr(monitor, "meters", None)
                tap = meters.new_player(sr) if meters is not None else None
                level = Monitor(sr, monitor.monitor_gain)
                cursor = 0
                channels = 1 if audio.ndim == 1 else audio.shape[1]

                def fill(out, frames, timing, status):
                    nonlocal cursor
                    n = min(frames, len(audio) - cursor)
                    out[:n] = audio[cursor:cursor+n].reshape(n, channels)
                    out[n:] = 0.
                    level.apply(out, monitor.monitor_gain)
                    if tap is not None:
                        tap.push(out[:, 0])
                    cursor += n
                    if cursor == len(audio):
                        raise sd.CallbackStop

                sd.stop()
                self._stream = sd.OutputStream(samplerate=sr, channels=channels, dtype="float32",
                                               device=device, callback=fill)
                try:
                    self._stream.start()
                except Exception:
                    self._close_stream()
                    raise
            self._sounding = take
            return True

    def stop(self, take=None):
        """Stop the sound and drop every earlier request. A Stop that arrives late leaves newer audio alone."""
        import sounddevice as sd

        with self._lock:
            take = self._number(take)
            self._newest = max(self._newest, take)
            if self._sounding > take:
                return
            self._close_stream()
            try:
                sd.stop()
            except Exception:
                pass


playback = Playback()  # shared, because the stream behind it is shared
STOPPED = {"ok": False, "stopped": True, "msg": "Stopped"}
