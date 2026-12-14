"""Explicit movement encoding and learner/behavior start contracts."""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass

from movement_action_encoding import (
    critic_action_encoding_metadata,
    normalize_critic_action_encoding,
)


MOVEMENT_TIMING_CONTRACT_VERSION = "global-joint-transition-independent-starts-v1"
MOVEMENT_ABLATION_PRESETS = {
    "A": ("raw_heading", 10000, 10000, 10000),
    "B": ("sin_cos", 10000, 10000, 10000),
    "C": ("raw_heading", 2000, 10000, 10000),
    "D": ("sin_cos", 2000, 10000, 10000),
    "E": ("sin_cos", 2000, 10000, 20000),
}
MOVEMENT_START_FIELDS = (
    "movement_critic_start_steps",
    "movement_actor_start_steps",
    "movement_behavior_start_steps",
)


def _config_values(config):
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    return asdict(config) if is_dataclass(config) else vars(config)


def _start_steps(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a nonnegative integer")
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a nonnegative integer") from exc
    if integer < 0 or integer != value:
        raise ValueError(f"{field} must be a nonnegative integer")
    return integer


def resolve_movement_training_timing(config=None, *, default_warmup=10000):
    """Resolve legacy shared warmup without changing the supplied config."""
    values = _config_values(config)
    fallback = values.get("warmup_joint_transitions", default_warmup)
    return {
        field: _start_steps(
            fallback if values.get(field) is None else values[field], field
        )
        for field in MOVEMENT_START_FIELDS
    }


def movement_training_contract_metadata(config=None, *, action_dim=48):
    values = _config_values(config)
    return {
        **critic_action_encoding_metadata(
            action_dim,
            normalize_critic_action_encoding(
                values.get("movement_critic_action_encoding", "raw_heading")
            ),
        ),
        **resolve_movement_training_timing(values),
        "movement_training_timing_contract_version": MOVEMENT_TIMING_CONTRACT_VERSION,
        "movement_training_start_counter": "global_joint_transition_count",
    }


def resolve_movement_ablation_options(
    preset=None,
    *,
    encoding=None,
    critic_start_steps=None,
    actor_start_steps=None,
    behavior_start_steps=None,
):
    """Explicit arguments override a named preset; omitted fields stay legacy."""
    result = {}
    if preset is not None:
        if preset not in MOVEMENT_ABLATION_PRESETS:
            raise ValueError(f"unknown movement ablation preset: {preset}")
        selected = MOVEMENT_ABLATION_PRESETS[preset]
        result = dict(zip(("movement_critic_action_encoding", *MOVEMENT_START_FIELDS), selected))
    if encoding is not None:
        result["movement_critic_action_encoding"] = normalize_critic_action_encoding(encoding)
    for field, value in zip(
        MOVEMENT_START_FIELDS,
        (critic_start_steps, actor_start_steps, behavior_start_steps),
    ):
        if value is not None:
            result[field] = _start_steps(value, field)
    return result


def movement_ablation_provenance(preset, config, *, smoke=False):
    resolved = movement_training_contract_metadata(config)
    nominal = resolve_movement_ablation_options(preset) if preset else None
    matches = nominal is not None and all(resolved[key] == value for key, value in nominal.items())
    return {
        "preset": preset,
        "formal_ablation": bool(matches and not smoke),
        "smoke": bool(smoke),
        "preset_overridden": bool(nominal is not None and not matches),
        "resolved": resolved,
    }
