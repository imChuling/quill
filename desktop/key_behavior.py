"""Settle the previous action and select donor evidence for this key."""

from collections.abc import Callable

from desktop.key_pipeline import Capabilities, Context, Donor, KeyEvent, Selection


def select(
    event: KeyEvent, context: Context, target: Capabilities, retrieve: Callable
) -> Selection:
    pitch, velocity, art, prev, label, now, behavior, plan = event
    player, settings = context.player, context.settings
    response = None
    choice = getattr(player, "choice69", None) if ("action_choice" in settings.flags) else None
    if choice is not None and ("sequence_motion" in settings.flags):
        choice = getattr(player, "sequence70", None) or choice
    if choice is not None and player.last_on is not None:
        end = now if player.last_off is None else min(player.last_off, now)
        choice.settle(max(0.0, end - player.last_on))
    held_query = resonant = None
    key_gap = None
    native = target.native
    follow = (
        behavior
        and ("expressive_keys" in settings.flags)
        and ("follow_take" in settings.flags)
        and player is not None
        and player.phrase is not None
        and settings.voice != "poly"
        and art != "strum"
    )
    if follow and (target.hybrid or native):
        from desktop.phrase import next_valid_row

        next_valid_row(player, now, skip_lead=bool(native and target.expressive_detail))
    learned = (
        follow
        and native
        and ("learned_behavior" in settings.flags)
        and getattr(player, "model", None) is not None
        and target.detail
        and target.expressive_detail
        and settings.gain > 0
    )
    portable = None
    # The automatic router internally emits "plain" for pulsed attacks.
    # Only its unified flag distinguishes this from a written plain note.
    pulsed = (
        plan is not None
        and getattr(plan[0], "unified", False)
        and getattr(plan[0], "excitation", None) == "pulsed"
    )
    if (
        learned
        and plan is not None
        and (pulsed or not getattr(plan[0], "manual", True))
        and ("portable_behavior" in settings.flags)
        and ("articulation" in settings.flags)
        and settings.mode == "label_factor61"
    ):
        from desktop.portable import plan as boundary_plan

        portable = boundary_plan(
            player, pitch, prev if pulsed or art in ("legato", "slide") else -1, now, settings.gain
        )
    elif player is not None and getattr(player, "portable_cue", None) is not None:
        player.portable_cue = None
    if (
        learned
        and plan is not None
        and (pulsed or not getattr(plan[0], "manual", True))
        and ("held_actions" in settings.flags)
        and ("articulation" in settings.flags)
        and settings.mode == "label_factor61"
        and getattr(player, "held_actions", None) is not None
    ):
        from desktop.held_actions import query

        held_query = query(player, pitch, velocity, now)
        if "breath_response" in settings.flags:
            key_gap = (
                2.0
                if player.last_on is None
                else 0.0
                if player.last_off is None
                else max(0.0, now - player.last_off)
            )
        if "resonant_actions" in settings.flags:
            resonant = getattr(player, "resonant_actions", None)
    if player is not None and getattr(player, "action_credit", None) is not None:
        player.action_credit = None
    previous_cue = None
    if learned:
        joined = prev >= 0 and art in ("slide", "legato")
        if player.action is not None:
            player.previous_accent = float(player.action.values[0])
            previous_cue = player.action.cue
        memory = getattr(player, "memory", None) if ("phrase_memory" in settings.flags) else None
        response = (
            getattr(player, "response", None) if ("player_response" in settings.flags) else None
        )
        if response is not None and memory is not None and ("habits" in settings.flags):
            response = getattr(player, "habits", None) or response
        retrieval = now
        if (
            settings.mode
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
            )
            and plan is not None
            and getattr(plan[0], "unified", False)
            and joined
        ):
            from desktop.settling import evidence_time

            retrieval = evidence_time(player, now)
        player.action = player.model.next(
            player, pitch, velocity, retrieval, joined, phrase=memory, response=response
        )
        player.position = player.phrase.order.index(player.action.row)
    elif player is not None:
        player.action = None
    controls = retrieve() if behavior else None
    return Selection(
        controls,
        follow,
        learned,
        response,
        previous_cue,
        portable,
        pulsed,
        held_query,
        resonant,
        key_gap,
        choice,
        donor=Donor(player.row, player.action) if follow and controls is not None else None,
    )
