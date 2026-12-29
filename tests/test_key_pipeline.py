"""Exercise the trained-key boundaries without a checkpoint or audio device."""

import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from desktop.key_adapter import DEFAULT_PIPELINE
from desktop.key_pipeline import (
    AcousticPlan,
    Capabilities,
    GesturePlan,
    GestureProfile,
    NoteAudio,
    Receiver,
    Selection,
)
from desktop.performance import play_key


def press(source, voice, behavior=True, art="pluck"):
    return play_key(source, voice, 64, 90, art, -1, 0, 1.25, behavior)


def test_handoff_is_per_note_and_preserves_controls():
    controls = (object(),)
    action = object()
    source = SimpleNamespace(_live_player=None, _live_ctl=Mock(return_value=controls))
    voice = SimpleNamespace(native="a", drive=0.42, render_key=Mock())
    calls = []

    def behavior(event, context, capabilities, retrieve):
        assert capabilities == Capabilities(native=True)
        assert context.player is None
        calls.append(event)
        return Selection(retrieve())

    def planner(event, context, profile, selection):
        assert selection.controls is controls
        assert isinstance(profile, GestureProfile) and profile.drive == 0.42
        calls.append(event)
        return GesturePlan(selection.controls, action)

    def response(event, context, receiver, selection, plan):
        assert isinstance(receiver, Receiver) and not hasattr(receiver, "render_key")
        assert plan.gesture is action and plan.controls is selection.controls
        calls.append(event)
        return AcousticPlan(plan.controls, action, "pluck", protected=True)

    source._key_pipeline = replace(
        DEFAULT_PIPELINE, behavior=behavior, planner=planner, response=response
    )
    assert press(source, voice) is voice.render_key.return_value
    assert len(calls) == 3 and calls[0] is calls[1] is calls[2]
    source._live_ctl.assert_called_once_with(64, 90, "pluck", -1, label=0, now=1.25)
    voice.render_key.assert_called_once_with(64, 90, controls, action, excitation="pluck")


@pytest.mark.parametrize("stage", ["behavior", "planner", "response", "synthesis"])
def test_one_stage_can_be_replaced_without_affecting_other_players(stage):
    voice = SimpleNamespace(render_key=Mock())
    hook = Mock(wraps=getattr(DEFAULT_PIPELINE, stage))
    if stage == "synthesis":
        hook.return_value = NoteAudio.from_samples([0.0, 0.1])
    source = SimpleNamespace(
        _live_player=None, _key_pipeline=replace(DEFAULT_PIPELINE, **{stage: hook})
    )
    result = press(source, voice, False)
    if stage == "synthesis":
        hook.assert_called_once_with(64, 90, AcousticPlan(None))
        assert result is hook.return_value
        voice.render_key.assert_not_called()
    else:
        voice.render_key.assert_called_once_with(64, 90, None, None)
        assert result is voice.render_key.return_value
    press(SimpleNamespace(_live_player=None), voice, False)
    hook.assert_called_once()


@pytest.mark.parametrize("mode,art", [("poly", "pluck"), ("solo", "strum")])
def test_bypassing_follow_resets_history_without_dropping_controls(mode, art):
    player = SimpleNamespace(phrase=object(), key_history=object(), envelope="sustain")
    source = SimpleNamespace(
        _live_player=player,
        _live_ctl=Mock(return_value=(1,)),
        _voice_mode=mode,
        _follow_take=True,
        _expressive_keys=True,
        _protect_timbre=True,
    )
    voice = SimpleNamespace(native="a", render_key=Mock())
    press(source, voice, art=art)
    assert player.key_history is None
    voice.render_key.assert_called_once_with(64, 90, (1,), None, excitation="sustain")


def test_live_and_roll_use_instance_pipeline():
    from desktop.trained_keys import render_keys
    from ui.bridge import QuillBridge

    class StopBeforeAudio(Exception):
        pass

    engine = Mock(side_effect=StopBeforeAudio)
    b = QuillBridge(key_pipeline=replace(DEFAULT_PIPELINE, synthesis=engine))
    b._trained = SimpleNamespace()
    with pytest.raises(StopBeforeAudio):
        b.note_on(67, 90, "pluck")
    with pytest.raises(StopBeforeAudio):
        render_keys(b, [dict(midi=69, vel=90, start=0.0, len=0.3, art="pluck")], None)
    assert [call.args[0] for call in engine.call_args_list] == [67, 69]


def test_stages_do_not_import_one_another_or_the_bridge():
    stages = {"key_behavior", "key_gesture", "key_response", "key_synthesis"}
    for name in stages | {"key_pipeline"}:
        source = Path(__file__).resolve().parents[1] / "desktop" / (name + ".py")
        forbidden = {"ui", "desktop.trained_keys", "desktop.key_adapter"}
        forbidden.update("desktop." + stage for stage in stages)
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""] + [
                    f"{node.module}.{item.name}" for item in node.names
                ]
            elif isinstance(node, ast.Import):
                modules = [item.name for item in node.names]
            else:
                continue
            for module in modules:
                assert module not in forbidden and not module.startswith("ui.")
