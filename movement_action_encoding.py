"""Critic-only movement action features; replay and physical commands stay raw."""

import math
import operator

import torch


CRITIC_ACTION_ENCODING_SCHEMA_VERSION = "movement-critic-action-encoding-v1"
RAW_HEADING = "raw_heading"
SIN_COS = "sin_cos"
CRITIC_ACTION_ENCODINGS = (RAW_HEADING, SIN_COS)


def normalize_critic_action_encoding(value):
    encoding = RAW_HEADING if value is None else str(value)
    if encoding not in CRITIC_ACTION_ENCODINGS:
        raise ValueError(
            "critic_action_encoding must be 'raw_heading' or 'sin_cos'; "
            f"got {value!r}"
        )
    return encoding


def critic_action_input_dim(action_dim, encoding=RAW_HEADING):
    encoding = normalize_critic_action_encoding(encoding)
    try:
        dimension = operator.index(action_dim)
    except TypeError as exc:
        raise ValueError("action_dim must be a positive integer") from exc
    if isinstance(action_dim, bool) or dimension <= 0:
        raise ValueError("action_dim must be a positive integer")
    if encoding == RAW_HEADING:
        return dimension
    if dimension % 3:
        raise ValueError("sin_cos encoding requires speed/heading/vertical blocks")
    return dimension // 3 * 4


def critic_action_encoding_metadata(action_dim=48, encoding=RAW_HEADING):
    encoding = normalize_critic_action_encoding(encoding)
    return {
        "movement_critic_action_encoding": encoding,
        "movement_critic_action_encoding_schema_version": (
            CRITIC_ACTION_ENCODING_SCHEMA_VERSION
        ),
        "movement_critic_action_input_dim": critic_action_input_dim(
            action_dim, encoding
        ),
    }


def encode_critic_action(action, encoding=RAW_HEADING):
    """Keep raw values or encode each block as speed, sin(pi*h), cos(pi*h), vz.

    No detach, NumPy conversion, clamping or physical command projection occurs
    here: the actor objective needs the gradient through the periodic features.
    """

    encoding = normalize_critic_action_encoding(encoding)
    if encoding == RAW_HEADING:
        return action
    if not torch.is_tensor(action) or action.ndim < 1:
        raise ValueError("sin_cos encoding requires a movement action tensor")
    output_dim = critic_action_input_dim(action.shape[-1], encoding)
    blocks = action.reshape(*action.shape[:-1], -1, 3)
    angle = blocks[..., 1] * math.pi
    return torch.stack(
        (blocks[..., 0], torch.sin(angle), torch.cos(angle), blocks[..., 2]),
        dim=-1,
    ).reshape(*action.shape[:-1], output_dim)


def probe_heading_seam(critic, state, action, *, uav_indices=0, epsilon=0.001):
    """Measure Q gaps across the angle seam and an equal interior angle change.

    Inputs are one raw action per state. Exactly one selected UAV heading is
    replaced in each copy. This read-only probe consumes no random stream and
    does not modify parameters, training mode, gradients, or caller tensors.
    """

    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
        raise ValueError("heading probe epsilon must be between zero and 0.5")
    if state.ndim != 2 or action.ndim != 2 or len(state) != len(action):
        raise ValueError("heading probe needs equally sized 2-D state/action batches")
    if action.shape[-1] % 3 or len(action) == 0:
        raise ValueError("heading probe needs nonempty speed/heading/vertical blocks")
    indices = torch.as_tensor(uav_indices, device=action.device)
    if indices.dtype == torch.bool or indices.is_floating_point():
        raise ValueError("heading probe UAV indices must be integers")
    if indices.ndim == 0:
        indices = indices.expand(len(action))
    if indices.shape != (len(action),):
        raise ValueError("heading probe needs one UAV index per state")
    indices = indices.to(dtype=torch.long)
    if torch.any(indices < 0) or torch.any(indices >= action.shape[-1] // 3):
        raise ValueError("heading probe UAV index is outside the action blocks")
    rows = torch.arange(len(action), device=action.device)
    headings = indices * 3 + 1
    variants = []
    for value in (-1.0 + epsilon, 1.0 - epsilon, -epsilon, epsilon):
        variant = action.detach().clone()
        variant[rows, headings] = value
        variants.append(variant)
    with torch.no_grad():
        outputs = [critic(state, variant).reshape(-1) for variant in variants]
        if any(output.shape != (len(action),) for output in outputs):
            raise ValueError("heading probe critic must return one scalar per state")
        seam_gap = (outputs[0] - outputs[1]).abs().detach().cpu()
        interior_gap = (outputs[2] - outputs[3]).abs().detach().cpu()
    return {
        "schema_version": "movement-heading-seam-q-probe-v1",
        "sample_count": len(action),
        "heading_epsilon": epsilon,
        "angular_gap_radians": 2.0 * math.pi * epsilon,
        "uav_indices": indices.detach().cpu().tolist(),
        "seam_abs_q_gap": seam_gap.tolist(),
        "interior_abs_q_gap": interior_gap.tolist(),
        "seam_mean_abs_q_gap": float(seam_gap.mean()),
        "interior_mean_abs_q_gap": float(interior_gap.mean()),
    }
