"""Performance controls shared by saved desktop sessions and research runs.

Keep the v1 field names and order. A missing field in a partial session must
stay absent. Applying a new setting still goes through the bridge setters.
"""

SESSION_CONTROLS = (
    "portable_behavior",
    "held_actions",
    "context_response",
    "breath_response",
    "position_response",
    "structure_response",
    "trajectory86",
    "evidence87",
    "sequence88",
    "phrase85",
    "touch84",
    "profile83",
    "decision82",
    "technique81",
    "target_response",
    "flow_response",
    "support_response",
    "modal_response",
    "nonlinear_response",
    "response_control",
    "sequence_motion",
    "action_choice",
    "energy_motion",
    "motion_paths",
    "resonant_actions",
    "capture_response",
    "protect_timbre",
    "trained_sound",
    "technique_mode",
    "articulation",
    "habits",
    "receiver_response",
    "player_response",
    "phrase_memory",
    "learned_behavior",
    "follow_take",
    "expressive_keys",
)

# trained_sound selects a renderer in the UI. It is not a bridge flag.
KEY_FLAGS = tuple(k for k in SESSION_CONTROLS if k not in ("technique_mode", "trained_sound"))


def performance_options(raw):
    from desktop.techniques import MODES

    result = {}
    for key in SESSION_CONTROLS:
        value = raw.get(key)
        if key == "technique_mode":
            if value in MODES:
                result[key] = value
        elif isinstance(value, bool):
            result[key] = value
    return result
