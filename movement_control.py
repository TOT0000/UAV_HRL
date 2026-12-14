"""Policy-parameter to feasible-command mapping; never a replay canonicalizer.

The legacy branch is an identity and imports no Torch/CUDA runtime. A command
already stored by ReplayBufferJoint must not pass through this mapping again.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import sys

import numpy as np

from movement_feature_schema import LOCAL_MOVEMENT_DIM, LOCAL_MOVEMENT_FEATURES


LEGACY_MOVEMENT_CONTROL = "legacy"
HEIGHT_FEASIBLE_ANTISAT = "height_feasible_antisat"
MOVEMENT_CONTROL_FIELDS = (
    "movement_control_variant", "movement_antisat_logit_limit",
    "movement_antisat_beta",
)
MOVEMENT_CONTROL_CONTRACT_VERSION = "state-height-feasible-command-pre-tanh-antisat-v1"
LEGACY_CONTROL_CONTRACT_VERSION = "legacy-policy-command-v1"
HEIGHT_OFFSET = next(i for i, item in enumerate(LOCAL_MOVEMENT_FEATURES) if item[0] == "position_z")
MAX_VERTICAL_SPEED_MPS = 2.0


def normalize_movement_control_variant(value=None):
    value = LEGACY_MOVEMENT_CONTROL if value is None else value
    if value not in (LEGACY_MOVEMENT_CONTROL, HEIGHT_FEASIBLE_ANTISAT):
        raise ValueError(f"unsupported movement_control_variant: {value!r}")
    return value


def _values(config):
    if config is None:
        return {}
    return dict(config) if isinstance(config, Mapping) else vars(config)


def _finite(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return number


def normalize_movement_control_config(config=None):
    values = _values(config)
    return {
        "movement_control_variant": normalize_movement_control_variant(values.get("movement_control_variant", LEGACY_MOVEMENT_CONTROL)),
        "movement_antisat_logit_limit": _finite(values.get("movement_antisat_logit_limit", 3.0), "movement_antisat_logit_limit", positive=True),
        "movement_antisat_beta": _finite(values.get("movement_antisat_beta", 0.001), "movement_antisat_beta"),
    }


def validate_height_bounds(height_bounds, *, num_uav=16):
    bounds = np.asarray(height_bounds, dtype=np.float64)
    if bounds.shape != (int(num_uav), 2) or not np.isfinite(bounds).all():
        raise ValueError(f"height bounds must be finite ({num_uav},2) actual UAV bounds")
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("each UAV maximum altitude must exceed its minimum altitude")
    return tuple(tuple(map(float, row)) for row in bounds)


def movement_control_metadata(config=None, *, height_bounds=None, command_seconds=None):
    values = _values(config)
    options = normalize_movement_control_config(values)
    variant = options["movement_control_variant"]
    result = dict(options)
    result["movement_control_contract_version"] = (
        LEGACY_CONTROL_CONTRACT_VERSION if variant == LEGACY_MOVEMENT_CONTROL else MOVEMENT_CONTROL_CONTRACT_VERSION
    )
    result["movement_control_configuration"] = {
        **options,
        "policy_parameter_semantics": "actor tanh output; exploration and original domain/role projection precede mapping",
        "replay_command_semantics": (
            "legacy final normalized policy command" if variant == LEGACY_MOVEMENT_CONTROL else
            "once-mapped feasible normalized velocity command; never remapped by replay or Critic.forward"
        ),
        "height_mapping_scope": "policy-owned active vertical coordinate only",
        "height_bounds_source": "runtime UAV min_AGL/max_AGL, checked at each episode reset",
        "state_height_source": "position_z normalized as (z-min_AGL)/(max_AGL-min_AGL); original float32 observation precision",
        "mapping_cadence": "once per movement decision, held over all routing substeps",
        "regularizer_scope": "active vertical pre-tanh logits, actor loss only; environment/replay reward unchanged",
    }
    supplied = height_bounds if height_bounds is not None else values.get("movement_height_bounds")
    if supplied is not None:
        result["movement_height_bounds"] = [list(row) for row in validate_height_bounds(supplied)]
    duration = command_seconds if command_seconds is not None else values.get("movement_command_seconds", 1.0)
    result["movement_command_seconds"] = _finite(duration, "movement_command_seconds", positive=True)
    result["movement_max_vertical_speed_mps"] = MAX_VERTICAL_SPEED_MPS
    return result


def _torch_for(value):
    module = sys.modules.get("torch")
    return module if module is not None and module.is_tensor(value) else None


def policy_to_feasible_command(
    policy_command, *, movement_mask, heights=None, lower_bounds=None,
    upper_bounds=None, height_bounds=None, state=None, command_seconds=1.0,
    max_vertical_speed=MAX_VERTICAL_SPEED_MPS, variant=HEIGHT_FEASIBLE_ANTISAT,
):
    """Map projected policy parameters once; preserve horizontal/inactive fields.

    Behavior supplies actual heights/bounds. Actor/target updates supply the
    recorded state and the same checked per-UAV bounds. No role/domain clipping
    or critic action encoding is hidden here. The caller must not remap a replay
    command. Torch operations retain action gradients.
    """
    if normalize_movement_control_variant(variant) == LEGACY_MOVEMENT_CONTROL:
        return policy_command
    dt = _finite(command_seconds, "movement_command_seconds", positive=True)
    vmax = _finite(max_vertical_speed, "max_vertical_speed", positive=True)
    torch = _torch_for(policy_command)
    if torch is not None:
        action = policy_command
        if action.shape[-1] % 3:
            raise ValueError("policy command must contain three coordinates per UAV")
        n = action.shape[-1] // 3
        blocks = action.reshape(*action.shape[:-1], n, 3)
        mask = torch.as_tensor(movement_mask, device=action.device)
        if tuple(mask.shape) != tuple(blocks.shape[:-1]) or not torch.logical_or(mask == 0, mask == 1).all():
            raise ValueError("movement mask shape/values must match the action batch and UAVs")
        mask = mask.bool()
        if not torch.isfinite(action).all() or (blocks[..., 2].abs() > 1.0).any():
            raise ValueError("height mapping requires finite domain-projected vertical parameters in [-1,1]")
        if height_bounds is not None:
            checked = validate_height_bounds(height_bounds, num_uav=n)
            bounds = torch.as_tensor(checked, dtype=action.dtype, device=action.device)
            lower, upper = bounds[:, 0], bounds[:, 1]
        else:
            if lower_bounds is None or upper_bounds is None:
                raise ValueError("actual per-UAV height bounds are required")
            lower = torch.as_tensor(lower_bounds, dtype=action.dtype, device=action.device)
            upper = torch.as_tensor(upper_bounds, dtype=action.dtype, device=action.device)
        if not torch.isfinite(lower).all() or not torch.isfinite(upper).all() or not (upper > lower).all():
            raise ValueError("invalid actual height bounds")
        if heights is None:
            if state is None or tuple(state.shape[:-1]) != tuple(action.shape[:-1]) or state.shape[-1] < n * LOCAL_MOVEMENT_DIM:
                raise ValueError("state must match the action batch and original local movement feature layout")
            z_norm = state[..., HEIGHT_OFFSET:n * LOCAL_MOVEMENT_DIM:LOCAL_MOVEMENT_DIM]
            if not torch.isfinite(z_norm).all() or ((z_norm < -1e-6) | (z_norm > 1 + 1e-6)).any():
                raise ValueError("state normalized height is outside its original bounds")
            z = lower + z_norm.clamp(0.0, 1.0) * (upper - lower)
        else:
            z = torch.as_tensor(heights, dtype=action.dtype, device=action.device)
        if tuple(z.shape) != tuple(mask.shape) or not torch.isfinite(z).all():
            raise ValueError("actual heights must match the action batch and UAVs")
        if ((z < lower - 1e-5) | (z > upper + 1e-5)).any():
            raise ValueError("height mapping requires an in-bounds runtime state")
        low = torch.maximum(torch.full_like(z, -vmax), (lower - z) / dt)
        high = torch.minimum(torch.full_like(z, vmax), (upper - z) / dt)
        if (low > high).any():
            raise ValueError("no feasible vertical interval")
        vz = low + (blocks[..., 2] + 1.0) * 0.5 * (high - low)
        vertical = torch.where(mask, vz / vmax, blocks[..., 2])
        return torch.stack((blocks[..., 0], blocks[..., 1], vertical), dim=-1).reshape_as(action)

    action = np.asarray(policy_command)
    if not np.issubdtype(action.dtype, np.floating):
        action = action.astype(np.float32)
    if action.shape[-1] % 3:
        raise ValueError("policy command must contain three coordinates per UAV")
    n = action.shape[-1] // 3
    blocks = action.reshape(*action.shape[:-1], n, 3)
    mask = np.asarray(movement_mask)
    if mask.shape != blocks.shape[:-1] or not np.logical_or(mask == 0, mask == 1).all():
        raise ValueError("movement mask shape/values must match the action batch and UAVs")
    mask = mask.astype(bool, copy=False)
    if not np.isfinite(action).all() or np.any(np.abs(blocks[..., 2]) > 1.0):
        raise ValueError("height mapping requires finite domain-projected vertical parameters in [-1,1]")
    if height_bounds is not None:
        bounds = np.asarray(validate_height_bounds(height_bounds, num_uav=n), dtype=np.float64)
        lower, upper = bounds[:, 0], bounds[:, 1]
    else:
        if lower_bounds is None or upper_bounds is None:
            raise ValueError("actual per-UAV height bounds are required")
        lower, upper = np.asarray(lower_bounds, dtype=np.float64), np.asarray(upper_bounds, dtype=np.float64)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or not np.all(upper > lower):
        raise ValueError("invalid actual height bounds")
    if heights is None:
        state = np.asarray(state) if state is not None else None
        if state is None or state.shape[:-1] != action.shape[:-1] or state.shape[-1] < n * LOCAL_MOVEMENT_DIM:
            raise ValueError("state must match the action batch and original local movement feature layout")
        z_norm = state[..., HEIGHT_OFFSET:n * LOCAL_MOVEMENT_DIM:LOCAL_MOVEMENT_DIM]
        if not np.isfinite(z_norm).all() or np.any((z_norm < -1e-6) | (z_norm > 1 + 1e-6)):
            raise ValueError("state normalized height is outside its original bounds")
        z = lower + np.clip(z_norm, 0.0, 1.0) * (upper - lower)
    else:
        z = np.asarray(heights, dtype=np.float64)
    if z.shape != mask.shape or not np.isfinite(z).all():
        raise ValueError("actual heights must match the action batch and UAVs")
    if np.any((z < lower - 1e-5) | (z > upper + 1e-5)):
        raise ValueError("height mapping requires an in-bounds runtime state")
    low, high = np.maximum(-vmax, (lower-z)/dt), np.minimum(vmax, (upper-z)/dt)
    if np.any(low > high):
        raise ValueError("no feasible vertical interval")
    vz = low + (blocks[..., 2] + 1.0) * 0.5 * (high-low)
    result = blocks.copy()
    result[..., 2] = np.where(mask, vz/vmax, blocks[..., 2])
    return result.reshape(action.shape)


def vertical_antisaturation_loss(logits, movement_mask, logit_limit=3.0):
    """Mean squared pre-tanh excess over active vertical coordinates only."""
    torch = _torch_for(logits)
    if torch is None:
        raise TypeError("anti-saturation loss requires Torch logits with gradients")
    limit = _finite(logit_limit, "movement_antisat_logit_limit", positive=True)
    if logits.shape[-1] % 3:
        raise ValueError("logits must contain three coordinates per UAV")
    blocks = logits.reshape(*logits.shape[:-1], -1, 3)
    mask = torch.as_tensor(movement_mask, device=logits.device)
    if tuple(mask.shape) != tuple(blocks.shape[:-1]) or not torch.logical_or(mask == 0, mask == 1).all():
        raise ValueError("anti-saturation mask must match the action batch and UAVs")
    weights = mask.to(dtype=logits.dtype)
    count = weights.sum()
    vertical = torch.where(mask.bool(), blocks[..., 2], torch.zeros_like(blocks[..., 2]))
    if not torch.isfinite(vertical).all():
        raise ValueError("active vertical pre-tanh logits must be finite")
    loss = (torch.relu(vertical.abs()-limit).square() * weights).sum() / count.clamp_min(1.0)
    return loss
