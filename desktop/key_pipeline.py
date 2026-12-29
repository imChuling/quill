"""Per-key contracts shared by the keyboard and the trained piano roll.

Only the player owns phrase history. Stage results belong to one note. Their
arrays and the legacy gesture are handed forward without copying or caching.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np


class NoteAudio:
    """The live mixer consumes the attack immediately. Rolls await future."""

    future: Future

    def __init__(self, attack, release):
        self.data = attack
        self.release = release
        self.tail = None
        self.cancelled = False
        self.complete = False

    @classmethod
    def from_samples(cls, samples, *, loop_start=0, release=1.0):
        """A synchronous mono engine can publish a complete note in one call."""
        note = cls((np.asarray(samples, dtype=np.float32), loop_start), release)
        note.complete = True
        note.future = Future()
        note.future.set_result(None)
        return note


def check_note(note):
    """Validate injected backends on the key thread, before scheduling."""
    if not isinstance(note, NoteAudio) or not isinstance(getattr(note, "future", None), Future):
        raise TypeError("Synthesis must return NoteAudio with a completion future")
    samples, start = note.data
    if (
        not isinstance(samples, np.ndarray)
        or samples.ndim != 1
        or samples.dtype.kind != "f"
        or not isinstance(start, (int, np.integer))
        or not 0 <= start < len(samples)
        or not np.isfinite(samples).all()
    ):
        raise ValueError("NoteAudio needs finite mono samples and a valid loop start")
    if not np.isfinite(note.release) or note.release < 0:
        raise ValueError("Invalid NoteAudio release")


class KeyEvent(NamedTuple):
    pitch: int
    velocity: int
    art: str
    previous: int
    label: int
    time: float
    behavior: bool | str | None
    technique: tuple | None = None


@dataclass(frozen=True, slots=True)
class Settings:
    flags: frozenset[str] = frozenset()
    mode: str = "off"
    gain: float = 1.0
    voice: str = "solo"
    wheel: float | None = None
    depth: float = 0.0
    ready: bool = False
    streaming: bool = False
    # The saved controls are named analysis78 through analysis88. Keep their
    # numeric order so an older session selects the same stages on reload.
    studies: tuple[str, ...] = ("on",) * 11

    def study(self, number: int) -> str:
        return self.studies[number - 78]


@dataclass(frozen=True, slots=True)
class Capabilities:
    native: bool = False
    hybrid: bool = False
    detail: bool = False
    expressive_detail: bool = False


@dataclass(frozen=True, slots=True)
class GestureProfile:
    capabilities: Capabilities
    drive: float | None = None
    articulation_db: object = None
    hybrid: object = None
    matched: bool = False


@dataclass(frozen=True, slots=True)
class Receiver:
    """Calibration and response models only. No decoder or audio device."""

    profile: GestureProfile
    carry: Callable
    nonlinear72: object = None
    capture_spectrum: object = None
    receiver74: object = None
    modal73: object = None
    target78: object = None
    material79: object = None
    body89: object = None
    mode89: str | None = None
    excitation: object = None
    response: object = None
    phase_slopes: object = None
    attack_support: float = 0.0
    acoustic: object = None
    continuous: object = None


@dataclass(frozen=True, slots=True)
class Context:
    player: object
    settings: Settings


@dataclass(frozen=True, slots=True)
class Donor:
    """Identity of a retrieved phrase row. Direct controls have no donor."""

    row: int
    action: object = None


@dataclass(frozen=True, slots=True)
class Selection:
    """Direct controls are self-contained. Only a donor enables bank lookup.

    follow and learned describe selection, never permission to reuse stale
    cursor state from another model or the previous note.
    """

    controls: tuple | None
    follow: bool = False
    learned: bool = False
    response: object = None
    previous_cue: object = None
    portable: object = None
    pulsed: bool = False
    held_query: object = None
    resonant: object = None
    key_gap: float | None = None
    choice: object = None
    donor: Donor | None = None


class KeyGesture(Protocol):
    """Minimal shape for a custom gesture on the default decoder.

    Native connected notes also use entry(attack, sr). A controls-only
    planner can leave the gesture absent.
    """

    previous: int
    now: float

    def drive(self, pitch, response): ...
    def shape(self, samples, sr, fps): ...
    def tail(self, sr, release): ...


def validate_gesture(gesture: KeyGesture, native: bool):
    for name in ("previous", "now"):
        if not hasattr(gesture, name):
            raise TypeError(f"Gesture is missing {name}")
    methods = ["shape", "tail"]
    if not hasattr(gesture, "identity_drive"):
        methods.append("drive")
    if native and gesture.previous >= 0:
        methods.append("entry")
    for name in methods:
        if not callable(getattr(gesture, name, None)):
            raise TypeError(f"Gesture is missing {name}()")


@dataclass(frozen=True, slots=True)
class GesturePlan:
    controls: tuple | None
    gesture: KeyGesture | None = None
    detailed: bool = False
    path_mode: str | None = None


@dataclass(frozen=True, slots=True)
class AcousticPlan:
    controls: tuple | None
    gesture: KeyGesture | None = None
    excitation: str | None = None
    protected: bool = False


class BehaviorModel(Protocol):
    def __call__(
        self, event: KeyEvent, context: Context, capabilities: Capabilities, retrieve: Callable, /
    ) -> Selection: ...


class GesturePlanner(Protocol):
    def __call__(
        self, event: KeyEvent, context: Context, profile: GestureProfile, selected: Selection, /
    ) -> GesturePlan: ...


class AcousticResponse(Protocol):
    def __call__(
        self,
        event: KeyEvent,
        context: Context,
        receiver: Receiver,
        selected: Selection,
        plan: GesturePlan,
        /,
    ) -> AcousticPlan: ...


class SynthesisEngine(Protocol):
    def __call__(self, pitch: int, velocity: int, acoustic: AcousticPlan, /) -> NoteAudio: ...


@dataclass(frozen=True, slots=True)
class KeyPipeline:
    """Immutable composition, safe to share between separate player cursors."""

    behavior: BehaviorModel
    planner: GesturePlanner
    response: AcousticResponse
    synthesis: SynthesisEngine | None = None
    use_recorded_techniques: bool = True

    def play(
        self,
        event: KeyEvent,
        context: Context,
        target: Receiver,
        retrieve: Callable,
        synthesize: SynthesisEngine,
        *,
        prepare: Callable[[AcousticPlan], tuple | None] | None = None,
    ) -> NoteAudio:
        profile = target.profile
        selected = self.behavior(event, context, profile.capabilities, retrieve)
        plan = self.planner(event, context, profile, selected)
        acoustic = self.response(event, context, target, selected, plan)
        # The next key must see the same history even if its predecessor
        # was rendered by an entirely different backend.
        history = prepare(acoustic) if prepare is not None else None
        engine = synthesize if self.synthesis is None else self.synthesis
        note = engine(event.pitch, event.velocity, acoustic)
        if self.synthesis is not None:
            check_note(note)
        if context.player is not None and history is not None:
            context.player.key_history = history
        return note
