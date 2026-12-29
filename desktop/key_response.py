"""Adapt a note-local gesture to the calibrated receiver before synthesis."""

from desktop.key_pipeline import AcousticPlan, Context, GesturePlan, KeyEvent, Receiver, Selection


def _link(event, context, target, path_mode, gesture, ctl, strength):
    player, settings = context.player, context.settings
    pitch, velocity, decision = event.pitch, event.velocity, event.technique[0]
    unified = getattr(decision, "unified", False)
    if unified and decision.linked_row is None:
        from desktop.unified_drive import render_unlinked

        render_unlinked(player, target, gesture, pitch, velocity, ctl[2], strength)
    if getattr(decision, "linked_row", None) is not None:
        row = decision.linked_row
        if row == -1:
            row = player.linked.anchor(player, velocity, player.row)
        from desktop.transfer import MODES as transfer_modes

        router = (
            player.motion_index
            if path_mode
            in (
                "label_articulation",
                "label_continuous",
                "label_fidelity",
                "label_response",
                "label_identity",
                "label_motion",
            )
            else player.evidence
            if path_mode == "label_evidence"
            else player.continuity
            if path_mode in transfer_modes + ("label_contour",)
            else player.linked
        )
        if path_mode in (
            "label_articulation",
            "label_continuous",
            "label_fidelity",
            "label_response",
            "label_identity",
            "label_motion",
        ):
            scale = (
                target.profile.articulation_db if ("receiver_response" in settings.flags) else None
            )
            gesture.articulated = path_mode == "label_articulation"
            identity = path_mode in (
                "label_identity",
                "label_response",
                "label_fidelity",
                "label_continuous",
                "label_articulation",
            )
            ctl = router.apply(
                gesture, ctl, pitch, strength, row, decision, None if identity else scale
            )
            if identity and target.excitation is not None:
                if unified:
                    from desktop.unified_drive import apply as excite

                    excite(player.excitation_bank, gesture, row, pitch, velocity, ctl[2], strength)
                from desktop.identity import prepare

                prepare(gesture, pitch, target.response, ctl[2])
                if path_mode in (
                    "label_response",
                    "label_fidelity",
                    "label_continuous",
                    "label_articulation",
                ):
                    from desktop.phase_response import prepare as phase

                    phase(gesture, target.phase_slopes, ctl[2])
                    if path_mode in ("label_fidelity", "label_continuous", "label_articulation"):
                        from desktop.fidelity import protect, ripple

                        if path_mode in ("label_articulation", "label_continuous"):
                            from desktop.continuous_actions import response as reattack

                            reattack(gesture, target.phase_slopes)
                        protect(gesture, target.attack_support)
                        if hasattr(gesture, "clock"):
                            from desktop.gesture_clock import receiver

                            receiver(gesture, target, ctl[2])
                        if not (getattr(gesture, "linked", None) or {}).get("level_only"):
                            ctl = ripple(gesture, ctl, player, pitch, decision, strength)
                            if (
                                path_mode in ("label_articulation", "label_continuous")
                                and not decision.manual
                            ):
                                from desktop.continuous_actions import modulate

                                ctl = modulate(gesture, ctl, player, pitch, strength)
        else:
            ctl = router.apply(gesture, ctl, pitch, strength, row, decision)
        if path_mode in transfer_modes and getattr(player, "transfer", None):
            ctl = player.transfer.realize(gesture, ctl, router, row)
        if not hasattr(gesture, "linked") and player.flow is not None:
            player.flow.apply(gesture, player.row, velocity, strength, True)
        if path_mode == "label_lift":
            player.linked.damp(gesture, row, strength)
    return ctl


def _transition(event, context, target, selected, gesture, ctl, strength):
    player, settings = context.player, context.settings
    pitch, label, plan = event.pitch, event.label, event.technique
    previous = event.previous if event.art in ("slide", "legato") else -1
    portable, pulsed = selected.portable, selected.pulsed
    if settings.mode in (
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
        target.carry(gesture)
        if settings.mode in (
            "label_context",
            "label_evolution",
            "label_factor61",
            "label_intent60",
            "label_grace60",
            "label_shape59",
            "label_course",
            "label_residual",
            "label_residual_context",
            "label_stable",
            "label_contour56",
        ):
            if plan is not None and getattr(plan[0], "unified", False):
                from desktop.context_action import apply as contextualize

                contextualize(player, gesture, pitch, ctl[2], strength)
            else:
                player.context_history = None
    if hasattr(gesture, "fast_approach"):
        from desktop.gesture_clock import approach

        ctl = approach(gesture, ctl, pitch, strength)
    if settings.mode in (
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
    ):
        if plan is not None and getattr(plan[0], "unified", False):
            from desktop.evolution import apply as evolve

            if settings.mode in (
                "label_factor61",
                "label_intent60",
                "label_grace60",
                "label_shape59",
                "label_course",
                "label_residual",
                "label_residual_context",
                "label_stable",
                "label_contour56",
            ):
                from desktop.settling import apply as settle

                style = settings.mode
                ctl = evolve(
                    player,
                    gesture,
                    ctl,
                    pitch,
                    strength,
                    plan[0],
                    use_history=False,
                    style=style
                    if style
                    in (
                        "label_factor61",
                        "label_intent60",
                        "label_grace60",
                        "label_shape59",
                        "label_course",
                        "label_residual",
                        "label_residual_context",
                    )
                    else None,
                )
                if style in ("label_factor61", "label_intent60", "label_grace60"):
                    from desktop.intent import annotate

                    annotate(player, gesture)
                if (
                    style in ("label_factor61", "label_intent60", "label_grace60", "label_shape59")
                    and getattr(player, "pending_shape", None) is not None
                ):
                    from desktop.gesture_shape import finish

                    ctl = finish(player, gesture, ctl, pitch, plan[0], strength)
                if style == "label_factor61":
                    from desktop.factor import apply as apply_factor

                    ctl = apply_factor(player, gesture, ctl, pitch, plan[0], strength)
                if settings.mode == "label_contour56":
                    ctl = settle(player, gesture, ctl, pitch, strength, plan[0])
            else:
                ctl = evolve(player, gesture, ctl, pitch, strength, plan[0])
        else:
            player.evolution_state = None
            player.entry_history = None
    if (
        portable is not None
        and (pulsed or previous >= 0)
        and label != 2
        and getattr(gesture, "local_kind", None) != "impact"
        and not hasattr(gesture, "tech_slide")
        and hasattr(gesture, "boundary")
    ):
        gesture.portable = portable
    return ctl


def _energy(event, context, target, selected, controls, action):
    pitch, velocity, now = event.pitch, event.velocity, event.time
    player, settings = context.player, context.settings
    held_query, resonant = selected.held_query, selected.resonant
    choice, pulsed = selected.choice, selected.pulsed
    receiver = target.nonlinear72 if ("nonlinear_response" in settings.flags) else None
    if (
        ("capture_response" in settings.flags)
        and target.capture_spectrum is not None
        and controls is not None
        and hasattr(action, "boundary")
    ):
        action.capture_spectrum = True
        phrasing = getattr(player, "phrasing", None)
        if (
            phrasing is not None
            and ("learned_behavior" in settings.flags)
            and settings.mode == "label_factor61"
        ):
            phrasing.apply(action, player.row, controls[2], settings.gain)
    if held_query is not None and controls is not None and hasattr(action, "boundary"):
        if pulsed:
            action.held_restrike = True
        elif hasattr(action, "decision") and getattr(action, "local_kind", None) not in (
            "pulsed",
            "impact",
        ):
            controls = (resonant or player.held_actions).apply(
                held_query, player, action, controls, pitch, now, settings.gain
            )
        if (
            resonant is not None
            and getattr(action, "capture_spectrum", False)
            and (pulsed or hasattr(action, "held_trace"))
        ):
            from desktop.resonant_actions import develop

            develop(resonant, player, action, controls[0], pitch, settings.gain, pulsed)
            paths = getattr(player, "motion_paths", None)
            if not pulsed and paths is not None and ("motion_paths" in settings.flags):
                controls = paths.apply(
                    held_query, player, action, controls, pitch, now, settings.gain
                )
                dynamics = choice or getattr(player, "energy_motion", None)
                if dynamics is not None and ("energy_motion" in settings.flags):
                    amount = settings.gain
                    dynamics.apply(held_query, action, amount)
                    response = getattr(player, "response71", None)
                    if (
                        response is not None
                        and ("response_control" in settings.flags)
                        and dynamics is getattr(player, "sequence70", None)
                    ):
                        response.attach(action, amount)
        # A narrow-band receiver may have no supported harmonic table.
        # Keep the selected B's slow dynamics without pretending to know
        # that receiver's overtones. Manual, impact and short paths stay intact.
        elif (
            receiver is not None
            and target.capture_spectrum is None
            and not pulsed
            and getattr(action, "held_trace", None) is not None
            and resonant is not None
            and choice is not None
            and choice is getattr(player, "sequence70", None)
            and all(
                flag in settings.flags
                for flag in (
                    "response_control",
                    "capture_response",
                    "motion_paths",
                    "energy_motion",
                )
            )
        ):
            amount = settings.gain
            choice.apply(held_query, action, amount)
            player.response71.attach(action, amount)
        if hasattr(action, "response71"):
            if receiver is None:
                from desktop.response71 import shape_level

                action.boundary.goal = shape_level(action.boundary.goal, action.response71)
            else:
                from desktop.nonlinear72 import level

                action.response72 = receiver.key(pitch, velocity)
                action.boundary.goal = level(
                    action.boundary.goal, action.response71, action.response72
                )
    return controls


def _support(event, context, target, selected, action):
    player, settings = context.player, context.settings
    pitch, velocity = event.pitch, event.velocity
    held_query, key_gap = selected.held_query, selected.key_gap
    if (
        ("support_response" in settings.flags)
        and ("modal_response" in settings.flags)
        and settings.mode == "label_factor61"
        and getattr(action, "local_kind", None) in ("impact", "sustain")
    ):
        from desktop.support74 import prepare

        action.support74 = prepare(
            action,
            getattr(player, "actions74", None),
            target.receiver74,
            pitch,
            velocity,
            settings.gain,
        )
        if "flow_response" in settings.flags:
            from desktop.flow75 import attach

            continuation = (
                getattr(player, "context76", None)
                if ("context_response" in settings.flags)
                else None
            )
            if continuation is not None and key_gap is not None:
                continuation = getattr(player, "breath77", continuation)
            attach(
                action,
                getattr(player, "flow75", None),
                target.receiver74,
                pitch,
                settings.gain,
                continuation,
                held_query,
                key_gap,
            )
            if key_gap is not None and ("target_response" in settings.flags):
                from desktop.target78 import prepare as target_response

                target_response(
                    action,
                    continuation,
                    target.target78,
                    pitch,
                    held_query,
                    key_gap,
                    settings.study(78),
                )
                if ("position_response" in settings.flags) and continuation is not None:
                    from desktop.position79 import prepare as place

                    place(
                        action,
                        getattr(player, "position79", None),
                        target.material79,
                        held_query,
                        key_gap,
                        settings.gain,
                        settings.study(79),
                    )
    if (
        ("structure_response" in settings.flags)
        and key_gap is not None
        and (
            getattr(action, "capture_spectrum", False)
            or (("capture_response" in settings.flags) and getattr(target.modal73, "modes", ()))
        )
        and all(
            flag in settings.flags
            for flag in (
                "position_response",
                "target_response",
                "context_response",
                "flow_response",
                "support_response",
                "modal_response",
            )
        )
    ):
        from desktop.structure80 import prepare as organize

        organize(
            action,
            getattr(player, "structure80", None),
            target.receiver74,
            held_query,
            key_gap,
            settings.gain,
            settings.study(80),
        )


def _expression(event, context, target, selected, controls, action):
    player, settings = context.player, context.settings
    pitch, plan = event.pitch, event.technique
    held_query, key_gap = selected.held_query, selected.key_gap
    if (
        ("technique81" in settings.flags)
        and held_query is not None
        and plan is not None
        and not getattr(plan[0], "manual", True)
        and (settings.wheel is None or 0.15 < settings.wheel < 0.5)
        and controls is not None
        and hasattr(action, "boundary")
    ):
        from desktop.technique81 import apply as apply_technique

        evidence = None
        if (
            ("evidence87" in settings.flags)
            and all(
                flag in settings.flags
                for flag in ("trajectory86", "phrase85", "touch84", "profile83", "decision82")
            )
            and getattr(player, "touch84", None) is not None
            and getattr(action, "capture_spectrum", False)
            and target.receiver74
            and not target.receiver74.free
        ):
            evidence = getattr(player, "evidence87", None)
        sequence = (
            getattr(player, "sequence88", None)
            if evidence is not None and ("sequence88" in settings.flags)
            else None
        )
        controls = apply_technique(
            player,
            action,
            controls,
            pitch,
            held_query,
            key_gap,
            settings.gain,
            settings.study(81),
            policy=(settings.study(82) if ("decision82" in settings.flags) else None),
            profile=(settings.study(83) if ("profile83" in settings.flags) else None),
            evidence=evidence,
            evidence_mode=settings.study(87),
            sequence=sequence,
            sequence_mode=settings.study(88),
        )
        if (
            ("touch84" in settings.flags)
            and ("profile83" in settings.flags)
            and getattr(player, "touch84", None) is not None
            and hasattr(action, "profile83")
        ):
            if (
                ("trajectory86" in settings.flags)
                and ("phrase85" in settings.flags)
                and getattr(player, "trajectory86", None)
                and getattr(action, "capture_spectrum", False)
                and target.receiver74
                and not target.receiver74.free
            ):
                renderer = evidence or player.trajectory86
                controls = renderer.apply(
                    player, action, controls, pitch, settings.gain, settings.study(86)
                )
                if sequence is not None:
                    controls = sequence.finish(action, controls)
            player.touch84.plan(action, settings.gain, settings.study(84))
            if ("phrase85" in settings.flags) and getattr(player, "phrase85", None):
                player.phrase85.plan(player, action, key_gap, settings.gain, settings.study(85))
    return controls


def respond(
    event: KeyEvent, context: Context, target: Receiver, selected: Selection, gesture: GesturePlan
) -> AcousticPlan:
    player, settings = context.player, context.settings
    plan, key_gap = event.technique, selected.key_gap
    controls, action = gesture.controls, gesture.gesture
    if gesture.detailed:
        strength = float(settings.gain)
        if gesture.path_mode is not None:
            controls = _link(event, context, target, gesture.path_mode, action, controls, strength)
        controls = _transition(event, context, target, selected, action, controls, strength)
    controls = _energy(event, context, target, selected, controls, action)
    if action is not None:
        _support(event, context, target, selected, action)
    controls = _expression(event, context, target, selected, controls, action)
    if (
        ("protect_timbre" in settings.flags)
        and player is not None
        and ("expressive_keys" in settings.flags)
        and controls is not None
    ):
        if (
            target.body89 is not None
            and ("sequence88" in settings.flags)
            and ("capture_response" in settings.flags)
            and settings.voice != "poly"
            and plan is not None
            and (
                not getattr(plan[0], "manual", True) or getattr(plan[0], "automatic_strike", False)
            )
            and getattr(action, "support74", None) is not None
        ):
            state = action.support74
            action.body89 = target.body89
            action.touch90 = getattr(player, "touch90", None)
            dynamics = getattr(player, "dynamics89", None)
            if dynamics is not None and target.mode89 in ("on", "motion"):
                action.motion89 = dynamics.plan(
                    state.row,
                    key_gap is not None and key_gap < 0.032,
                    state.impact,
                    min(1.0, settings.gain),
                )
        return AcousticPlan(controls, action, player.envelope, protected=True)
    return AcousticPlan(controls, action)
