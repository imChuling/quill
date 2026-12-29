"""Turn a selected action into a per-note gesture. No audio is produced here."""

from types import SimpleNamespace

import numpy as np

from desktop.key_pipeline import Context, GesturePlan, GestureProfile, KeyEvent, Selection
from desktop.performance import NativeGesture, capture_gesture, matched_gesture, matched_vibrato


def _technique(event, context, gesture, ctl, previous, strength):
    player, settings = context.player, context.settings
    pitch, velocity, prev, plan = event.pitch, event.velocity, event.previous, event.technique
    path_mode = None
    from desktop.technique_policy import realize

    decision, player.policy_cue, _ = plan
    labeled = settings.mode.startswith("label_")
    inflect = settings.mode == "inflect" or (labeled and player.policy is not None)
    ctl = realize(
        player, gesture, ctl, pitch, strength, decision, player.inflections if inflect else None
    )
    if labeled:
        from desktop.labels import shape_edge

        shape_edge(player, gesture, decision, ctl, strength, prev >= 0 and plan[2] < 0)
    energy = (
        getattr(player, "energy", None)
        if settings.mode in ("label_energy", "label_envelope")
        else None
    )
    profile = (
        getattr(player, "drive_profile", None)
        if settings.mode in ("label_drive", "label_shape")
        else None
    )
    local_kind = getattr(decision, "excitation", None)
    if local_kind is not None:
        if getattr(decision, "linked_row", None) is not None and player.linked.recovery is not None:
            profile = player.linked.recovery
        else:
            profile = player.local_drive.profiles[local_kind]
        gesture.local_kind = local_kind
        gesture.local_response = settings.mode != "label_events"
    if inflect or energy is not None or profile is not None:
        ctl = player.held_motion.extend(player, gesture, ctl, decision, pitch, strength)
        gesture.streaming = settings.streaming
        if profile is not None:
            ctl = profile.apply(
                gesture, ctl, strength, local_kind is not None or settings.mode == "label_drive"
            )
            if (
                settings.mode in ("label_flow", "label_path")
                and getattr(player, "flow", None) is not None
            ):
                player.flow.apply(
                    gesture, player.row, velocity, strength, settings.mode == "label_flow"
                )
        elif energy is not None:
            ctl = energy.apply(gesture, ctl, strength)
        if labeled and inflect:
            player.vocabulary.pressure(gesture, ctl, decision, pitch)
        path_mode = settings.mode
        if path_mode in (
            "label_factor61",
            "label_intent60",
            "label_grace60",
            "label_shape59",
            "label_course",
            "label_residual",
            "label_residual_context",
            "label_stable",
            "label_contour56",
            "label_evolution",
            "label_context",
            "label_chain",
            "label_sequence",
            "label_gesture",
        ) and getattr(decision, "unified", False):
            gesture.clock = getattr(player, "gesture_clock", None)
            if path_mode in (
                "label_factor61",
                "label_intent60",
                "label_grace60",
                "label_shape59",
                "label_course",
                "label_residual",
                "label_residual_context",
                "label_stable",
                "label_contour56",
                "label_evolution",
                "label_context",
                "label_chain",
                "label_sequence",
            ):
                gesture.clock = getattr(
                    player,
                    "action_chain"
                    if path_mode
                    in (
                        "label_factor61",
                        "label_intent60",
                        "label_grace60",
                        "label_shape59",
                        "label_course",
                        "label_residual",
                        "label_residual_context",
                        "label_stable",
                        "label_contour56",
                        "label_evolution",
                        "label_context",
                        "label_chain",
                    )
                    else "sequence_clock",
                    None,
                )
                if gesture.clock is not None:
                    gesture.clock.begin(gesture)
            gesture.prior_pitch = player.key_history[1] if player.key_history else previous
            gesture.clock_decision = decision
        if path_mode in (
            "label_factor61",
            "label_intent60",
            "label_grace60",
            "label_shape59",
            "label_course",
            "label_residual",
            "label_residual_context",
            "label_stable",
            "label_contour56",
            "label_evolution",
            "label_context",
            "label_chain",
            "label_sequence",
            "label_gesture",
            "label_unified",
        ):
            path_mode = "label_articulation"
    elif settings.mode == "perform":
        ctl = player.sustain_motion.extend(player, gesture, ctl, decision, pitch, strength)
    return ctl, path_mode


def plan_gesture(
    event: KeyEvent, context: Context, profile: GestureProfile, selected: Selection
) -> GesturePlan:
    pitch, label, art, prev, now, plan = (
        event.pitch,
        event.label,
        event.art,
        event.previous,
        event.time,
        event.technique,
    )
    player, settings = context.player, context.settings
    target = profile.capabilities
    body, native = profile.hybrid, target.native
    ctl, follow, learned = selected.controls, selected.follow, selected.learned
    response, previous_cue = selected.response, selected.previous_cue
    gesture = None
    if follow and ctl is not None and selected.donor is not None:
        donor = selected.donor
        if player is None or donor.row is None or player.row != donor.row:
            raise ValueError("Selected donor row no longer matches the phrase cursor")
        if learned and (donor.action is None or player.action is not donor.action):
            raise ValueError("Learned donor requires its current action")
        previous = prev if art in ("slide", "legato") else -1
        make = matched_gesture if profile.matched else capture_gesture
        strength = float(settings.gain)
        if native and target.detail:
            from desktop.key_detail import detailed_controls

            ctl, gesture = detailed_controls(player, pitch, label, strength, previous, now, ctl)
            gesture.neutral = profile.drive
            if target.expressive_detail and strength > 0:
                from desktop.boundary import Boundary

                gesture.boundary = Boundary(gesture, strength, ctl[2])
                if learned:
                    from desktop.behavior_model import apply_action

                    ctl = apply_action(player, gesture, ctl, pitch, label)
                    if player.action.personal and ("receiver_response" in settings.flags):
                        from desktop.receiver import prepare

                        ctl = prepare(
                            player,
                            gesture,
                            ctl,
                            pitch,
                            label,
                            habits=response is not None
                            and response is getattr(player, "habits", None),
                        )
                    if (
                        ("articulation" in settings.flags)
                        and gesture.boundary.joined
                        and player.action.step
                        and label != 2
                    ):
                        from desktop.articulation import request

                        # A read-only branch. Do not feed target depth into
                        # the donor's autoregressive action history.
                        gesture.separation = request(
                            player.interpretation,
                            player.action.cue,
                            previous_cue,
                            profile.articulation_db,
                            strength,
                        )
                if plan is not None:
                    ctl, path_mode = _technique(event, context, gesture, ctl, previous, strength)
                    return GesturePlan(ctl, gesture, True, path_mode)
                elif settings.mode != "off":
                    from desktop.techniques import active, transfer

                    # The original technique helpers need only these controller values.
                    knobs = SimpleNamespace(
                        _technique_mode=settings.mode,
                        _expressive_keys="expressive_keys" in settings.flags,
                        _follow_take="follow_take" in settings.flags,
                        _live_ready=settings.ready,
                        _live_gain=settings.gain,
                        _voice_mode=settings.voice,
                        _live_vib=settings.wheel,
                        params={"vibdepth": settings.depth},
                    )
                    if active(knobs, target, player):
                        ctl = transfer(knobs, player, gesture, ctl, pitch, label, strength)
            return GesturePlan(ctl, gesture, True)
        if (native or make is matched_gesture) and label == 1 and player.row in player.motion:
            ctl = matched_vibrato(player.motion[player.row][0], pitch, strength, ctl)
        if native:
            if label == 1 and player.row in player.motion:
                base = 440 * 2 ** ((pitch - 69) / 12)
                hz = base * np.exp2(np.clip(1200 * np.log2(ctl[0] / base), -35, 35) / 1200)
                loop = np.clip(ctl[5], -35, 35) if ctl[5] is not None else None
                ctl = (hz, *ctl[1:5], loop, *ctl[6:])
            contour = matched_gesture(player, strength, previous, now, ctl)
            gesture = NativeGesture(**vars(contour))
            gesture.set_entry(player, strength)
        elif body is not None:
            from desktop.hybrid import articulation, phrasing_pitch

            ctl = phrasing_pitch(player, pitch, label, strength, ctl)
            if label == 1 and player.row in player.motion:
                # Match the paper's bounded vibrato range while retaining the source clock.
                nominal = 440 * 2 ** ((pitch - 69) / 12)
                c = 1200 * np.log2(ctl[0] / nominal)
                factor = min(1.0, 35.0 / max(1.0, np.max(abs(c))))
                loop = ctl[5] * factor if ctl[5] is not None else None
                ctl = (nominal * np.exp2(factor * c / 1200), *ctl[1:5], loop, *ctl[6:])
            gesture = articulation(player, strength, previous, now, ctl, body)
        else:
            gesture = make(player, strength, previous, now, ctl)
    elif player is not None:
        player.key_history = None
    return GesturePlan(ctl, gesture)
