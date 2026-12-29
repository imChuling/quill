"""Bind a single key to the active library, calibration and decoder."""

from desktop.key_behavior import select
from desktop.key_gesture import plan_gesture
from desktop.key_pipeline import (
    AcousticPlan,
    Capabilities,
    Context,
    GestureProfile,
    KeyEvent,
    KeyPipeline,
    Receiver,
    Settings,
    validate_gesture,
)
from desktop.key_response import respond
from desktop.performance_options import KEY_FLAGS

DEFAULT_PIPELINE = KeyPipeline(select, plan_gesture, respond)


def _settings(source):
    return Settings(
        flags=frozenset(k for k in KEY_FLAGS if getattr(source, "_" + k, False)),
        mode=getattr(source, "_technique_mode", "off"),
        gain=getattr(source, "_live_gain", 1.0),
        voice=getattr(source, "_voice_mode", "solo"),
        # None means untouched. A wheel value of zero is a manual choice.
        wheel=getattr(source, "_live_vib", None),
        depth=getattr(source, "params", {}).get("vibdepth", 0.0),
        ready=getattr(source, "_live_ready", False),
        streaming=getattr(getattr(source, "engine", None), "_stream", None) is not None,
        # Positions match Settings.study(number) and the saved session keys.
        studies=tuple(getattr(source, f"_analysis{i}", "on") for i in range(78, 89)),
    )


def _receiver(voice):
    def carry(gesture):
        # The clock compares object identity across notes, including after a swap.
        from desktop.sequence_clock import carry as advance

        advance(gesture, voice)

    hybrid = getattr(voice, "hybrid", None)
    capabilities = Capabilities(
        bool(getattr(voice, "native", "")),
        hybrid is not None,
        getattr(voice, "detail", False),
        getattr(voice, "expressive_detail", False),
    )
    profile = GestureProfile(
        capabilities,
        getattr(voice, "drive", None),
        getattr(voice, "articulation_db", None),
        hybrid,
        bool(getattr(voice, "match", "")),
    )
    return Receiver(
        profile,
        carry,
        nonlinear72=getattr(voice, "nonlinear72", None),
        capture_spectrum=getattr(voice, "capture_spectrum", None),
        receiver74=getattr(voice, "receiver74", None),
        modal73=getattr(voice, "modal73", None),
        target78=getattr(voice, "target78", None),
        material79=getattr(voice, "material79", None),
        body89=getattr(voice, "body89", None),
        mode89=getattr(voice, "mode89", None),
        excitation=getattr(voice, "excitation", None),
        response=getattr(voice, "response", None),
        phase_slopes=getattr(voice, "phase_slopes", None),
        attack_support=getattr(voice, "attack_support", 0.0),
        acoustic=getattr(voice, "acoustic", None),
        continuous=getattr(voice, "continuous", None),
    )


def dispatch(source, voice, event: KeyEvent):
    def retrieve():
        return source._live_ctl(
            event.pitch,
            event.velocity,
            event.art,
            event.previous,
            label=event.label,
            now=event.time,
        )

    options = {}

    def prepare(acoustic: AcousticPlan):
        if acoustic.protected:
            options["excitation"] = acoustic.excitation
        if acoustic.gesture is not None and hasattr(voice, "prepare_key"):
            gesture = acoustic.gesture
            if pipeline is not DEFAULT_PIPELINE:
                validate_gesture(gesture, getattr(voice, "native", False))
            options["prepared"], history = voice.prepare_key(
                event.pitch,
                acoustic.controls,
                gesture,
                options.get("excitation"),
                getattr(source._live_player, "key_history", None),
            )
            return history
        return None

    def synthesize(pitch, velocity, acoustic: AcousticPlan):
        # A desktop insert may bind a private decoder after planning, before
        # the attack and worker passes. Research callers keep their own voice.
        insert = getattr(getattr(source, "engine", None), "key_insert", None)
        target = insert(voice, event, acoustic, options) if insert else voice
        return target.render_key(pitch, velocity, acoustic.controls, acoustic.gesture, **options)

    pipeline = getattr(source, "_key_pipeline", None)
    if pipeline is None:
        pipeline = DEFAULT_PIPELINE
    return pipeline.play(
        event,
        Context(source._live_player, _settings(source)),
        _receiver(voice),
        retrieve,
        synthesize,
        prepare=prepare,
    )
