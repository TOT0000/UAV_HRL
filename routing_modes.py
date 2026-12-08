"""Selectable routing reward and candidate-set contracts.

Receiver locks belong to packet transmission continuity in both modes.
They are separate from the optional GS-direction and reachability gates.
"""

DEFAULT_ROUTING_MODE = "gs_reachable"
RANGE_PROGRESS_ROUTING_MODE = "range_progress"
ROUTING_MODES = (DEFAULT_ROUTING_MODE, RANGE_PROGRESS_ROUTING_MODE)


def normalize_routing_mode(value):
    mode = DEFAULT_ROUTING_MODE if value is None else str(value)
    if mode not in ROUTING_MODES:
        raise ValueError(f"unsupported routing mode: {mode!r}; choose {ROUTING_MODES}")
    return mode


def routing_mode_metadata(mode):
    """Override only contracts that change under the new routing mode."""
    mode = normalize_routing_mode(mode)
    result = {"routing_mode": mode}
    if mode == RANGE_PROGRESS_ROUTING_MODE:
        result.update({
            "routing_reward_contract_version":
                "shared-complete-delivery-plus-sender-completed-hop-gs-progress-v13",
            "routing_reward_progress_beta": 1.0,
            "mutual_next_hop_guard_default_enabled": False,
            "routing_reward_formula": (
                "per_sender_slot_reward = slot_total_all_useful_bits_"
                "delivered_to_gs / 10000 + sum_over_sender_completed_"
                "u2u_or_u2g_hops(packet_useful_bits * (sender_completion_"
                "distance_to_gs - receiver_completion_distance_to_gs) / 400) / 10000"
            ),
            "routing_reward_assignment": (
                "shared_timely_plus_late_complete_delivery_reward_plus_sender_"
                "local_completed_hop_progress; S2U excluded; late completed "
                "hops included; deadline violations remain an independent cost"
            ),
            "routing_episode_reward_aggregation": (
                "sum_shared_delivery_once_per_slot_plus_all_sender_progress"
            ),
            "routing_action_selection_contract_version":
                "physical-range-capacity-hol-lock-forwarding-only-v1",
            "routing_action_selection_policy": (
                "finite positive-capacity links within 400m 3D, with HOL receiver "
                "continuity; no GS-direction, GS-reachability or mutual-hop gate; "
                "forward when any legal forwarding action exists, otherwise WAIT"
            ),
            "routing_replay_mask_contract_version":
                "actual-physical-lock-selection-and-next-actual-selection-mask-v1",
        })
    return result


def resolve_routing_guard(mode, requested=None):
    """Physical-only routing cannot silently acquire a mutual-hop filter."""
    mode = normalize_routing_mode(mode)
    if requested not in (None, True, False, "on", "off"):
        raise ValueError("mutual-next-hop guard must be on or off")
    enabled = requested in (True, "on")
    if mode == RANGE_PROGRESS_ROUTING_MODE:
        if enabled:
            raise ValueError("range_progress requires --mutual-next-hop-guard off")
        return False
    return True if requested is None else enabled


def saved_routing_mode(resolved):
    """Legacy runs without this option retain their original strict routing."""
    nested = resolved.get("training_config") or {}
    outer = resolved.get("routing_mode")
    inner = nested.get("routing_mode")
    if outer is not None and inner is not None and outer != inner:
        raise RuntimeError("run routing_mode conflicts with its training_config")
    return normalize_routing_mode(outer if outer is not None else inner)


def restore_resume_routing_mode(resolved, requested=None):
    saved = saved_routing_mode(resolved)
    if requested is not None and normalize_routing_mode(requested) != saved:
        raise RuntimeError(
            f"resume routing_mode conflicts with saved run: saved={saved}, requested={requested}"
        )
    resolved["routing_mode"] = saved
    resolved.setdefault("training_config", {})["routing_mode"] = saved
    return saved
