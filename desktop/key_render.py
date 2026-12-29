"""Independent decoder noise for each CPU piano-roll render."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

_roll_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Quill-roll")
_roll_generator = ContextVar("quill_roll_generator", default=None)


@contextmanager
def offline_noise():
    """Start at the same draw as the live CPU stream without consuming it."""
    import torch

    generator = torch.Generator(device="cpu")
    generator.set_state(torch.get_rng_state())
    token = _roll_generator.set(generator)
    try:
        yield
    finally:
        _roll_generator.reset(token)


def bind_decoder(decode):
    """Capture the roll generator at note-on, before submitting continuations.

    The original noise layer calls torch.rand without a generator. Intercept
    CPU draws and lazy parameter initialization on the decoding thread. Saving/restoring the process RNG
    would roll back draws from concurrent live keys.
    """
    generator = _roll_generator.get()
    if generator is None:
        return decode

    import torch
    from torch.overrides import TorchFunctionMode

    class LocalNoise(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            options = kwargs or {}
            if (
                func in (torch.rand, torch.randn, torch.Tensor.uniform_, torch.Tensor.normal_)
                and options.get("generator") is None
            ):
                device = (
                    args[0].device
                    if args and isinstance(args[0], torch.Tensor)
                    else options.get("device")
                )
                if device is None or torch.device(device).type == "cpu":
                    options = dict(options, generator=generator)
            return func(*args, **options)

    def run(*args, **kwargs):
        with LocalNoise():
            return decode(*args, **kwargs)

    return run


def submit_sustain(live_worker, finish):
    """Keep expensive offline continuations out of the live note queue."""
    worker = _roll_worker if _roll_generator.get() is not None else live_worker
    return worker.submit(finish)


def render_take(render, *args, **kwargs):
    """Classic, Phrase and Reference decode synchronously on the caller."""
    with offline_noise():
        return bind_decoder(render)(*args, **kwargs)
