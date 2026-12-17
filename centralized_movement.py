import math
import os

import numpy as np
import torch

from experiment_config import (
    COM_PENALTY_DISTANCE_SCALE_M,
    COM_PENALTY_REFERENCE_DISTANCE_M,
    COM_CAPACITY_POTENTIAL_WEIGHT,
    COM_DISTANCE_POTENTIAL_WEIGHT,
    GROUND_STATION_POSITION_M,
    GROUND_ALTITUDE_M,
    GS_GATEWAY_HARD_RADIUS_M,
    GS_GATEWAY_PROJECTION_MODE,
    MOVEMENT_CONSTRAINT_WEIGHT_C9,
    MOVEMENT_CONSTRAINT_WEIGHT_COM,
    NUM_UAV,
    PERMANENT_GS_GATEWAY_UAV_ID,
    ROI_COUNT_MAX,
    S2U_COMMUNICATION_RANGE_M,
    TASK_POTENTIAL_NORMALIZATION_EPSILON,
    UAV_MAX_ALTITUDE_M,
)
from visual_sensing import (
    DEFAULT_ROI_RADIUS_M,
    vs_c10_edge_distances,
    vs_geometry,
)
from movement_feature_schema import (
    ACTIVE_MOVEMENT_TASK_TYPES,
    COVERAGE_GRID_SIZE,
    GLOBAL_MOVEMENT_DIM,
    LOCAL_MOVEMENT_DIM,
    LOCAL_MOVEMENT_FEATURES,
    MAX_SR_SLOTS,
    MOVEMENT_FEATURE_SCHEMA_VERSION,
    SR_MOVEMENT_DIM,
    SR_MOVEMENT_FEATURES,
    TASK_TYPES,
    movement_state_layout,
)
_MOVEMENT_STATE_LAYOUT = movement_state_layout(NUM_UAV)
if MAX_SR_SLOTS != ROI_COUNT_MAX:
    raise RuntimeError("movement SR slots must match the supported RoI maximum")
MOVEMENT_STATE_DIM = _MOVEMENT_STATE_LAYOUT.dimension
JOINT_ACTION_DIM = NUM_UAV * 3
BACKLOG_NORM_REF_BITS = 5e7
GT_COUNT_MAX = ROI_COUNT_MAX
HOVER_ACTION = (-1.0, 0.0, 0.0)


def movement_state_feature_schema():
    """Return the authoritative fixed ordering used by get_global_movement_state."""

    features = []
    for uav_id in range(NUM_UAV):
        base = uav_id * LOCAL_MOVEMENT_DIM
        for local_offset, (name, kind, minimum, maximum, normalization) in enumerate(
            LOCAL_MOVEMENT_FEATURES
        ):
            features.append(
                {
                    "index": base + local_offset,
                    "name": f"uav_{uav_id}.{name}",
                    "kind": kind,
                    "minimum": minimum,
                    "maximum": maximum,
                    "normalization": normalization,
                }
            )
    sr_base = _MOVEMENT_STATE_LAYOUT.sr_start
    for sr_id in range(MAX_SR_SLOTS):
        base = sr_base + sr_id * SR_MOVEMENT_DIM
        for offset, (name, kind, minimum, maximum, normalization) in enumerate(
            SR_MOVEMENT_FEATURES
        ):
            features.append(
                {
                    "index": base + offset,
                    "name": f"sr_{sr_id}.{name}",
                    "kind": kind,
                    "minimum": minimum,
                    "maximum": maximum,
                    "normalization": normalization,
                }
            )
    coverage_base = _MOVEMENT_STATE_LAYOUT.coverage_start
    for row in range(COVERAGE_GRID_SIZE):
        for column in range(COVERAGE_GRID_SIZE):
            features.append(
                {
                    "index": coverage_base + row * COVERAGE_GRID_SIZE + column,
                    "name": f"coverage_macro[{row},{column}]",
                    "kind": "continuous",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "normalization": "mean of boolean visited cells in macro grid cell",
                }
            )
    for offset, (name, normalization) in enumerate(
        (
            ("global_coverage", "mean of boolean visited bitmap"),
            ("found_gt_ratio", f"discovered GT count / {GT_COUNT_MAX}"),
            ("remaining_time", "remaining movement intervals / episode duration"),
        )
    ):
        features.append(
            {
                "index": coverage_base + COVERAGE_GRID_SIZE**2 + offset,
                "name": name,
                "kind": "continuous",
                "minimum": 0.0,
                "maximum": 1.0,
                "normalization": normalization,
            }
        )
    if len(features) != MOVEMENT_STATE_DIM:
        raise AssertionError(
            f"movement feature schema does not cover {MOVEMENT_STATE_DIM} dimensions"
        )
    continuous = [item["index"] for item in features if item["kind"] == "continuous"]
    discrete = [item["index"] for item in features if item["kind"] == "binary"]
    return {
        "schema_version": MOVEMENT_FEATURE_SCHEMA_VERSION,
        "dimension": MOVEMENT_STATE_DIM,
        "ordering": (
            f"{NUM_UAV} UAV blocks x {LOCAL_MOVEMENT_DIM}, "
            f"{MAX_SR_SLOTS} stable SR-id blocks x {SR_MOVEMENT_DIM}, "
            f"{COVERAGE_GRID_SIZE}x{COVERAGE_GRID_SIZE} coverage macro map "
            f"row-major, {GLOBAL_MOVEMENT_DIM} globals"
        ),
        "features": features,
        "continuous_indices": continuous,
        "discrete_indices": discrete,
    }


def projected_joint_action_schema():
    """Return the authoritative NUM_UAV-by-3 actor-action ordering."""

    components = (
        ("speed_scalar", "decoded to horizontal speed in [0, 10] m/s"),
        ("heading_scalar", "decoded to heading in [-pi, pi] radians"),
        ("vertical_scalar", "decoded to vertical speed in [-2, 2] m/s"),
    )
    features = []
    for uav_id in range(NUM_UAV):
        for local_offset, (name, semantics) in enumerate(components):
            features.append(
                {
                    "index": uav_id * 3 + local_offset,
                    "name": f"uav_{uav_id}.{name}",
                    "kind": "continuous",
                    "minimum": -1.0,
                    "maximum": 1.0,
                    "semantics": semantics,
                }
            )
    return {
        "dimension": JOINT_ACTION_DIM,
        "ordering": "UAV id ascending; speed, heading, vertical scalar",
        "range": [-1.0, 1.0],
        "projection": (
            "speed/vertical clamp to [-1,1], heading wraps periodically to [-1,1), "
            "then task-inactive UAV blocks become hover [-1,0,0]"
        ),
        "features": features,
        "continuous_indices": list(range(JOINT_ACTION_DIM)),
        "discrete_indices": [],
    }


def aggregate_coverage_map(visited_bitmap):
    bitmap = np.asarray(visited_bitmap, dtype=bool)
    if bitmap.ndim != 2:
        raise ValueError(f"visited_bitmap must be 2-D, got shape {bitmap.shape}")

    row_groups = np.array_split(np.arange(bitmap.shape[0]), COVERAGE_GRID_SIZE)
    col_groups = np.array_split(np.arange(bitmap.shape[1]), COVERAGE_GRID_SIZE)
    if any(group.size == 0 for group in (*row_groups, *col_groups)):
        raise ValueError(
            f"visited_bitmap {bitmap.shape} is too small for "
            f"{COVERAGE_GRID_SIZE}x{COVERAGE_GRID_SIZE} aggregation"
        )

    macro = np.empty((COVERAGE_GRID_SIZE, COVERAGE_GRID_SIZE), dtype=np.float32)
    covered_cells = 0
    for row_idx, rows in enumerate(row_groups):
        for col_idx, cols in enumerate(col_groups):
            patch = bitmap[np.ix_(rows, cols)]
            covered_cells += patch.size
            macro[row_idx, col_idx] = float(patch.mean())

    if covered_cells != bitmap.size:
        raise AssertionError(
            f"coverage aggregation lost cells: {covered_cells} != {bitmap.size}"
        )
    return macro.reshape(-1, order="C")


def _tasks_by_type(env, uav_id):
    grouped = {task_type: [] for task_type in TASK_TYPES}
    for task in env.multi_tasks.get(uav_id, []):
        task_type = task.get("task_type")
        if task_type in grouped:
            grouped[task_type].append(task)
    return grouped


def _assert_unique_target_tasks(uav_id, grouped_tasks):
    for task_type in ("FOV", "COM"):
        tasks = grouped_tasks[task_type]
        if len(tasks) > 1:
            target_ids = [
                task.get("target_obj_id", task.get("target_id")) for task in tasks
            ]
            raise ValueError(
                f"UAV {uav_id} has duplicate {task_type} targets: {target_ids}"
            )


def _target_object_id(task, task_type):
    if "target_obj_id" not in task:
        raise ValueError(
            f"{task_type} task is missing target_obj_id metadata: "
            f"target_id={task.get('target_id')}"
        )
    return int(task["target_obj_id"])


def normalized_com_link_quality(env, uav_id, task):
    sr_id = _target_object_id(task, "COM")
    utility = float(env.get_sr_uav_normalized_utility(uav_id, sr_id))
    if not math.isfinite(utility) or not 0.0 <= utility <= 1.0:
        raise RuntimeError("canonical normalized COM link quality is invalid")
    return utility


def fov_quality_transform(image_quality):
    """Return the canonical finite, positive, saturated FOV image quality."""

    try:
        value = float(image_quality)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def fov_sensing_progress(coverage_ratio, image_quality):
    """Return the legacy canonical FOV quality product for observations."""

    try:
        coverage = float(coverage_ratio)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(coverage):
        return 0.0
    return float(np.clip(coverage, 0.0, 1.0)) * fov_quality_transform(
        image_quality
    )


def _finite_position(position, dimensions):
    try:
        values = tuple(float(value) for value in position)
    except (TypeError, ValueError):
        return None
    if len(values) < dimensions or not all(
        math.isfinite(value) for value in values[:dimensions]
    ):
        return None
    return values


def _positive_finite_reference(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def normalized_s2u_range_gap_proximity(
    uav_position,
    sr_position,
    env_width,
    env_height,
    *,
    s2u_range_m=S2U_COMMUNICATION_RANGE_M,
    uav_max_altitude_m=UAV_MAX_ALTITUDE_M,
    ground_altitude_m=GROUND_ALTITUDE_M,
):
    """Return clipped 3-D proximity to the inclusive formal S2U range."""

    width = _positive_finite_reference(env_width, "environment width")
    height = _positive_finite_reference(env_height, "environment height")
    s2u_range = _positive_finite_reference(s2u_range_m, "S2U range")
    z_max = float(uav_max_altitude_m)
    z_ground = float(ground_altitude_m)
    if not math.isfinite(z_max) or not math.isfinite(z_ground) or z_max < z_ground:
        raise ValueError("altitude normalization bounds are invalid")
    uav = _finite_position(uav_position, 3)
    sr = _finite_position(sr_position, 3)
    if uav is None or sr is None:
        return 0.0
    distance = math.dist(uav[:3], sr[:3])
    range_gap = max(distance - s2u_range, 0.0)
    maximum_distance = math.sqrt(
        width**2 + height**2 + (z_max - z_ground) ** 2
    )
    maximum_gap = max(
        maximum_distance - s2u_range,
        TASK_POTENTIAL_NORMALIZATION_EPSILON,
    )
    progress = 1.0 - float(np.clip(range_gap / maximum_gap, 0.0, 1.0))
    return float(np.clip(progress, 0.0, 1.0))


def blended_com_progress(capacity_progress, distance_progress):
    capacity = float(capacity_progress)
    distance = float(distance_progress)
    if not math.isfinite(capacity):
        capacity = 0.0
    if not math.isfinite(distance):
        distance = 0.0
    progress = (
        COM_CAPACITY_POTENTIAL_WEIGHT * float(np.clip(capacity, 0.0, 1.0))
        + COM_DISTANCE_POTENTIAL_WEIGHT * float(np.clip(distance, 0.0, 1.0))
    )
    return float(np.clip(progress, 0.0, 1.0))


def get_global_movement_state(
    env, packet_engine, backlog_bits, c_ref_com, remaining_time
):
    if env.num_UAV != NUM_UAV:
        raise ValueError(f"centralized movement requires {NUM_UAV} UAVs, got {env.num_UAV}")
    if float(c_ref_com) <= 0 or not math.isfinite(float(c_ref_com)):
        raise ValueError(f"c_ref_com must be positive and finite, got {c_ref_com}")

    if backlog_bits is None:
        backlog_bits = packet_engine.backlog_bits

    local_features = []
    for uav_id in range(NUM_UAV):
        uav = env.uav_dict[uav_id]
        grouped = _tasks_by_type(env, uav_id)
        _assert_unique_target_tasks(uav_id, grouped)

        task_flags = [1.0 if grouped[name] else 0.0 for name in TASK_TYPES]

        z_min = float(getattr(uav, "min_AGL", 50.0))
        z_max = float(getattr(uav, "max_AGL", 200.0))
        z_span = max(z_max - z_min, 1e-9)
        position = [
            float(np.clip(uav.x_u / float(env.env_width), 0.0, 1.0)),
            float(np.clip(uav.y_u / float(env.env_height), 0.0, 1.0)),
            float(np.clip((uav.z_u - z_min) / z_span, 0.0, 1.0)),
        ]

        energy_norm = float(np.clip(uav.energy / float(env.E_max), 0.0, 1.0))
        queue_bits = max(float(backlog_bits.get(uav_id, 0.0)), 0.0)
        backlog_norm = float(
            np.clip(
                np.log1p(queue_bits) / np.log1p(BACKLOG_NORM_REF_BITS),
                0.0,
                1.0,
            )
        )

        fov_error = 0.0
        fov_target = [0.0, 0.0, 0.0]
        if grouped["FOV"]:
            task = grouped["FOV"][0]
            tx, ty, tz = map(float, task["target_pos"])
            _, image_score, _ = fov_task_metrics(env, uav_id, task)
            if math.isfinite(float(image_score)):
                fov_error = float(np.clip((float(image_score) - 1.0) / 3.0, -1.0, 1.0))
            fov_target = [
                float(np.clip(tx / float(env.env_width), 0.0, 1.0)),
                float(np.clip(ty / float(env.env_height), 0.0, 1.0)),
                float(np.clip(tz / max(z_max, 1e-9), 0.0, 1.0)),
            ]

        com_target = [0.0, 0.0, 0.0]
        com_capacity_norm = 0.0
        if grouped["COM"]:
            task = grouped["COM"][0]
            sr_id = _target_object_id(task, "COM")
            tx, ty, tz = map(float, env.SR_teams[sr_id].get_position())
            com_target = [
                float(np.clip(tx / float(env.env_width), 0.0, 1.0)),
                float(np.clip(ty / float(env.env_height), 0.0, 1.0)),
                float(np.clip(tz / max(z_max, 1e-9), 0.0, 1.0)),
            ]
            com_capacity_norm = normalized_com_link_quality(env, uav_id, task)

        uav_features = np.asarray(
            task_flags
            + position
            + [energy_norm, backlog_norm, fov_error]
            + fov_target
            + com_target
            + [com_capacity_norm],
            dtype=np.float32,
        )
        if uav_features.shape != (LOCAL_MOVEMENT_DIM,):
            raise AssertionError(
                f"UAV {uav_id} movement features have shape {uav_features.shape}"
            )
        local_features.append(uav_features)

    sr_features = []
    sr_by_id = {int(sr.id): sr for sr in env.SR_teams}
    if any(sr_id < 0 or sr_id >= MAX_SR_SLOTS for sr_id in sr_by_id):
        raise ValueError("SR id exceeds the fixed movement-observation slots")
    sr_backlog = getattr(packet_engine, "s2u_backlog_bits", {})
    for sr_id in range(MAX_SR_SLOTS):
        sr = sr_by_id.get(sr_id)
        if sr is None:
            sr_features.append(np.zeros(SR_MOVEMENT_DIM, dtype=np.float32))
            continue
        assigned_gt_id = getattr(sr, "assigned_gt_id", None)
        # Scenario manifests contain one dormant SR per eventual RoI.  A
        # pre-discovery SR is not observable: exposing even its valid bit or
        # current position would reveal the true RoI count before discovery.
        if assigned_gt_id is None:
            sr_features.append(np.zeros(SR_MOVEMENT_DIM, dtype=np.float32))
            continue
        x, y, z = map(float, sr.get_position())
        target = [0.0, 0.0, 0.0]
        gt = env.gts[int(assigned_gt_id)]
        tx, ty, tz = map(float, gt.get_position())
        target = [
            float(np.clip(tx / float(env.env_width), 0.0, 1.0)),
            float(np.clip(ty / float(env.env_height), 0.0, 1.0)),
            float(np.clip(tz / max(UAV_MAX_ALTITUDE_M, 1e-9), 0.0, 1.0)),
        ]
        direct = bool(env.is_s2g_in_range(sr_id))
        assigned_uav = packet_engine.assigned_com_uav(env, sr_id)
        support = bool(
            not direct
            and assigned_uav is not None
            and env.is_s2u_in_range(sr_id, assigned_uav)
        )
        waiting = bool(not direct and not support)
        backlog = max(float(sr_backlog.get(sr_id, 0.0)), 0.0)
        values = np.asarray(
            [
                1.0,
                float(np.clip(x / float(env.env_width), 0.0, 1.0)),
                float(np.clip(y / float(env.env_height), 0.0, 1.0)),
                float(np.clip(z / max(UAV_MAX_ALTITUDE_M, 1e-9), 0.0, 1.0)),
                *target,
                float(direct),
                float(support),
                float(waiting),
                float(
                    np.clip(
                        np.log1p(backlog) / np.log1p(BACKLOG_NORM_REF_BITS),
                        0.0,
                        1.0,
                    )
                ),
            ],
            dtype=np.float32,
        )
        if values.shape != (SR_MOVEMENT_DIM,):
            raise AssertionError("SR movement feature shape is invalid")
        sr_features.append(values)

    compressed_map = aggregate_coverage_map(env.visited_bitmap)
    found_count = int(env.count_found_targets())
    remaining_time = float(remaining_time)
    if not math.isfinite(remaining_time) or not 0.0 <= remaining_time <= 1.0:
        raise ValueError(
            f"remaining_time must be finite and within [0, 1], got {remaining_time}"
        )
    global_scalars = np.asarray(
        [
            float(np.asarray(env.visited_bitmap, dtype=bool).mean()),
            float(np.clip(found_count / GT_COUNT_MAX, 0.0, 1.0)),
            remaining_time,
        ],
        dtype=np.float32,
    )

    global_state = np.concatenate(
        local_features + sr_features + [compressed_map, global_scalars]
    ).astype(
        np.float32, copy=False
    )
    if global_state.shape != (MOVEMENT_STATE_DIM,):
        raise AssertionError(
            f"global movement state has shape {global_state.shape}, "
            f"expected ({MOVEMENT_STATE_DIM},)"
        )
    if not np.isfinite(global_state).all():
        raise ValueError("global movement state contains NaN or Inf")
    return global_state


def movement_mask_from_state(state):
    # VERIFICATION-ONLY (P7, UAV_VERIFY_IDLE_AGENT=1): UAVs whose only role is Hovering (no FOV/COM task)
    # are also policy-controlled; Search UAVs stay with the Search Path Manager and the permanent GS
    # gateway (UAV 0) stays fixed.
    idle_agent = os.environ.get("UAV_VERIFY_IDLE_AGENT") == "1"
    names = tuple(ACTIVE_MOVEMENT_TASK_TYPES) + (("Hovering",) if idle_agent else ())
    active_indices = tuple(TASK_TYPES.index(name) for name in names)
    if torch.is_tensor(state):
        if state.shape[-1] != MOVEMENT_STATE_DIM:
            raise ValueError(f"movement state must end in {MOVEMENT_STATE_DIM} features")
        local = state[..., : NUM_UAV * LOCAL_MOVEMENT_DIM].reshape(
            *state.shape[:-1], NUM_UAV, LOCAL_MOVEMENT_DIM
        )
        mask = local[..., list(active_indices)].amax(dim=-1) > 0.5
        if idle_agent:
            mask = mask.clone()
            mask[..., PERMANENT_GS_GATEWAY_UAV_ID] = False
        return mask

    state_array = np.asarray(state)
    if state_array.shape[-1] != MOVEMENT_STATE_DIM:
        raise ValueError(f"movement state must end in {MOVEMENT_STATE_DIM} features")
    local = state_array[..., : NUM_UAV * LOCAL_MOVEMENT_DIM].reshape(
        *state_array.shape[:-1], NUM_UAV, LOCAL_MOVEMENT_DIM
    )
    mask = np.max(local[..., list(active_indices)], axis=-1) > 0.5
    if idle_agent:
        mask = np.array(mask, dtype=bool, copy=True)
        mask[..., PERMANENT_GS_GATEWAY_UAV_ID] = False
    return mask


def validate_movement_mask(movement_mask):
    """Validate an explicit per-UAV projection mask without shape inference."""

    if torch.is_tensor(movement_mask):
        if movement_mask.ndim not in (1, 2) or movement_mask.shape[-1] != NUM_UAV:
            raise ValueError(
                f"movement mask must have shape ({NUM_UAV},) or (batch, {NUM_UAV})"
            )
        if movement_mask.dtype == torch.bool:
            return movement_mask
        if not (
            torch.is_floating_point(movement_mask)
            or movement_mask.dtype
            in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }
        ):
            raise TypeError("movement mask must be Boolean or numeric 0/1 values")
        if not torch.isfinite(movement_mask).all():
            raise ValueError("movement mask contains NaN or Inf")
        if not torch.logical_or(movement_mask == 0, movement_mask == 1).all():
            raise ValueError("movement mask numeric values must be exactly 0 or 1")
        return movement_mask.bool()

    mask = np.asarray(movement_mask)
    if mask.ndim not in (1, 2) or mask.shape[-1] != NUM_UAV:
        raise ValueError(
            f"movement mask must have shape ({NUM_UAV},) or (batch, {NUM_UAV})"
        )
    if mask.dtype == np.bool_:
        return mask
    if not np.issubdtype(mask.dtype, np.number):
        raise TypeError("movement mask must be Boolean or numeric 0/1 values")
    if not np.isfinite(mask).all():
        raise ValueError("movement mask contains NaN or Inf")
    if not np.logical_or(mask == 0, mask == 1).all():
        raise ValueError("movement mask numeric values must be exactly 0 or 1")
    return mask.astype(bool, copy=False)


def project_action_domain(raw_action):
    """Project speed/heading/vertical blocks without applying task masks."""

    if torch.is_tensor(raw_action):
        if raw_action.shape[-1] % 3 != 0 or not torch.isfinite(raw_action).all():
            raise ValueError("movement action must contain finite 3-value blocks")
        blocks = raw_action.reshape(*raw_action.shape[:-1], -1, 3)
        heading = blocks[..., 1]
        wrapped_heading = torch.where(
            torch.logical_and(heading >= -1.0, heading < 1.0),
            heading,
            torch.remainder(heading + 1.0, 2.0) - 1.0,
        )
        return torch.stack(
            (
                blocks[..., 0].clamp(-1.0, 1.0),
                wrapped_heading,
                blocks[..., 2].clamp(-1.0, 1.0),
            ),
            dim=-1,
        ).reshape_as(raw_action)

    action = np.asarray(raw_action, dtype=np.float32)
    if (
        action.shape[-1] % 3 != 0
        or not np.isfinite(action).all()
    ):
        raise ValueError("movement action must contain finite 3-value blocks")
    blocks = action.reshape(*action.shape[:-1], -1, 3).copy()
    blocks[..., 0] = np.clip(blocks[..., 0], -1.0, 1.0)
    heading = blocks[..., 1]
    blocks[..., 1] = np.where(
        np.logical_and(heading >= -1.0, heading < 1.0),
        heading,
        np.remainder(heading + 1.0, 2.0) - 1.0,
    )
    blocks[..., 2] = np.clip(blocks[..., 2], -1.0, 1.0)
    return blocks.reshape(action.shape)


def project_joint_action(raw_action, movement_state=None, *, movement_mask=None):
    """Apply fieldwise domain projection followed by the task movement mask.

    Existing callers may provide an unmasked movement state. Training callers
    should provide the explicit per-UAV true ``movement_mask`` stored with
    the transition. Exactly one control source is required.
    """

    if (movement_state is None) == (movement_mask is None):
        raise ValueError(
            "provide exactly one of movement_state or explicit movement_mask"
        )
    movable = (
        movement_mask_from_state(movement_state)
        if movement_mask is None
        else validate_movement_mask(movement_mask)
    )
    if torch.is_tensor(raw_action):
        if raw_action.shape[-1] != JOINT_ACTION_DIM:
            raise ValueError(f"joint action must end in {JOINT_ACTION_DIM} values")
        if not torch.is_tensor(movable):
            movable = torch.as_tensor(movable, device=raw_action.device)
        else:
            movable = movable.to(device=raw_action.device)
        if raw_action.shape[:-1] != movable.shape[:-1]:
            raise ValueError(
                "joint action batch dimensions must match movement mask batch dimensions"
            )
        projected_blocks = project_action_domain(raw_action).reshape(
            *raw_action.shape[:-1], NUM_UAV, 3
        )
        mask = movable.to(dtype=raw_action.dtype).unsqueeze(-1)
        hover = raw_action.new_tensor(HOVER_ACTION)
        projected = projected_blocks * mask + hover * (1.0 - mask)
        return projected.reshape_as(raw_action)

    action_array = np.asarray(raw_action, dtype=np.float32)
    if action_array.shape[-1] != JOINT_ACTION_DIM:
        raise ValueError(f"joint action must end in {JOINT_ACTION_DIM} values")
    if torch.is_tensor(movable):
        movable = movable.detach().cpu().numpy()
    movable = np.asarray(movable, dtype=bool)
    if action_array.shape[:-1] != movable.shape[:-1]:
        raise ValueError(
            "joint action batch dimensions must match movement mask batch dimensions"
        )
    blocks = project_action_domain(action_array).reshape(
        *action_array.shape[:-1], NUM_UAV, 3
    ).copy()
    blocks[~movable] = np.asarray(HOVER_ACTION, dtype=np.float32)
    return blocks.reshape(action_array.shape)


def project_local_action(raw_action):
    """Canonical projection for one decoded speed/heading/vertical block."""

    action = np.asarray(raw_action, dtype=np.float32)
    if action.shape != (3,):
        raise ValueError("local movement action must be three finite values")
    return project_action_domain(action)


def fov_task_geometry(env, uav_id, task):
    target = env.gts[_target_object_id(task, "FOV")]
    return vs_geometry(
        env.uav_dict[uav_id].get_position(), target.get_position(),
        float(getattr(target, "radius", DEFAULT_ROI_RADIUS_M)),
    )


def fov_task_metrics(env, uav_id, task):
    geometry = fov_task_geometry(env, uav_id, task)
    return geometry.coverage_ratio, geometry.image_quantity, geometry.sensing_valid_now


def calculate_movement_potentials(env, c_ref_com, backlog_bits=None):
    """Compatibility view: Search is external and VS/COM shaping was removed."""

    del c_ref_com, backlog_bits
    phi_search = float(np.asarray(env.visited_bitmap, dtype=bool).mean())
    return phi_search, 0.0, 0.0


_VERIFY_CONN_REFS = {}


def verify_connectivity_potential(env, traffic_mask, range_m=400.0, taper_m=60.0):
    """VERIFICATION-ONLY (P4): per-UAV connectivity potential.

    Graph: UAV i -> UAV j allowed when j is strictly closer (3-D) to the GS and within range_m,
    UAV i -> GS when within range_m (same direction rule as gs_reachable routing).
    Edge quality = expected capacity / reference capacity, tapered linearly to 0 over the last
    taper_m metres before the range cutoff. conn_j = widest-path (max-min) quality to the GS.
    Phi_i = conn_i (if i holds traffic) + mean over other traffic-holding UAVs j of
            [conn_j(all UAVs) - conn_j(all UAVs except i)]   (marginal relay contribution).
    Depends only on the current positions and assignment, so it is a valid shaping potential.
    """
    from Channel_model import (
        U2U_U2G_TX_POWER_DBM,
        a2g_expected_capacity_mbps,
        reference_u2g_max_capacity_mbps,
        reference_u2u_max_capacity_mbps,
        u2u_capacity_mbps,
    )
    from experiment_config import TOTAL_COMMUNICATION_BANDWIDTH_HZ as bandwidth

    if not _VERIFY_CONN_REFS:
        _VERIFY_CONN_REFS["u2u"] = float(reference_u2u_max_capacity_mbps(bandwidth))
        _VERIFY_CONN_REFS["u2g"] = float(reference_u2g_max_capacity_mbps(bandwidth))
    n = int(env.num_UAV)
    pos = np.asarray([env.uav_dict[i].get_position() for i in range(n)], dtype=np.float64)
    gs = np.asarray(getattr(env, "GS_pos", GROUND_STATION_POSITION_M), dtype=np.float64)
    d_gs = np.linalg.norm(pos - gs, axis=1)
    taper = lambda d: float(np.clip((range_m - d) / taper_m, 0.0, 1.0))
    w_gs = np.zeros(n)
    w = np.zeros((n, n))
    for i in range(n):
        if d_gs[i] <= range_m:
            cap = float(a2g_expected_capacity_mbps(tuple(pos[i]), tuple(gs), bandwidth, U2U_U2G_TX_POWER_DBM, True))
            w_gs[i] = min(1.0, cap / _VERIFY_CONN_REFS["u2g"]) * taper(d_gs[i])
        for j in range(n):
            if j == i or not d_gs[j] < d_gs[i]:
                continue
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if d <= range_m:
                cap = float(u2u_capacity_mbps(tuple(pos[i]), tuple(pos[j]), bandwidth))
                w[i, j] = min(1.0, cap / _VERIFY_CONN_REFS["u2u"]) * taper(d)
    order = np.argsort(d_gs, kind="stable")

    def widest(excluded):
        conn = np.zeros(n)
        for i in order:
            if i == excluded:
                continue
            best = w_gs[i]
            for j in order:
                if not d_gs[j] < d_gs[i]:
                    break
                if j == excluded or w[i, j] <= 0.0:
                    continue
                best = max(best, min(w[i, j], conn[j]))
            conn[i] = best
        return conn

    traffic = np.asarray(traffic_mask, dtype=bool)
    base = widest(-1)
    holders = np.flatnonzero(traffic)
    phi = np.zeros(n)
    for i in range(n):
        own = base[i] if traffic[i] else 0.0
        others = holders[holders != i]
        relay = float(np.mean(base[others] - widest(i)[others])) if len(others) else 0.0
        phi[i] = own + relay
    return phi


def verify_connectivity_penalty_share(env, range_m=400.0, free_m=340.0, weight=1.0):
    """VERIFICATION-ONLY (UAV_VERIFY_CONN_PENALTY=1): direct connectivity penalty, per-UAV share.

    For every traffic-holding UAV i (assigned FOV or COM), D_i is the minimax hop length of its best route to
    the GS under the gs_reachable rule (each hop strictly closer to the GS, every hop within range_m):
        D_i = min( d(i,GS) if d(i,GS) <= range_m else inf,
                   min over j closer to the GS with d(i,j) <= range_m of max(d(i,j), D_j) ).
    p_i = clip((D_i - free_m) / (range_m - free_m), 0, 1), so p_i = 1 when no route exists.
    Returned share = weight * p_i / (number of traffic-holding UAVs), matching the C9/COM share convention.
    Depends only on current positions and the assignment.
    """
    n = int(env.num_UAV)
    pos = np.asarray([env.uav_dict[i].get_position() for i in range(n)], dtype=np.float64)
    gs = np.asarray(getattr(env, "GS_pos", GROUND_STATION_POSITION_M), dtype=np.float64)
    d_gs = np.linalg.norm(pos - gs, axis=1)
    holders = np.array([
        bool(_tasks_by_type(env, u)["FOV"] or _tasks_by_type(env, u)["COM"]) for u in range(n)
    ])
    best = np.full(n, np.inf)
    for i in np.argsort(d_gs, kind="stable"):
        value = d_gs[i] if d_gs[i] <= range_m else np.inf
        for j in range(n):
            if j == i or not d_gs[j] < d_gs[i] or not np.isfinite(best[j]):
                continue
            hop = float(np.linalg.norm(pos[i] - pos[j]))
            if hop <= range_m:
                value = min(value, max(hop, best[j]))
        best[i] = value
    penalty = np.where(np.isfinite(best), np.clip((best - free_m) / (range_m - free_m), 0.0, 1.0), 1.0)
    penalty = np.where(holders, penalty, 0.0)
    count = int(holders.sum())
    return weight * penalty / max(count, 1)


def verify_shared_connectivity_penalty(env):
    """VERIFICATION-ONLY (UAV_VERIFY_CONN_PENALTY=shared): direct connectivity penalty split over the UAVs that
    can close the gap (see verify_connectivity.py), scaled by UAV_VERIFY_CONN_WEIGHT (default 2)."""
    from verify_connectivity import connectivity

    n = int(env.num_UAV)
    gs = np.asarray(getattr(env, "GS_pos", GROUND_STATION_POSITION_M), dtype=np.float64)
    pos = np.asarray([env.uav_dict[i].get_position() for i in range(n)], dtype=np.float64) - gs
    roles = [_tasks_by_type(env, i) for i in range(n)]
    holder = np.array([bool(r["FOV"] or r["COM"]) for r in roles])
    idle = np.array([bool(r["Hovering"]) for r in roles]) & ~holder
    if os.environ.get("UAV_VERIFY_IDLE_AGENT") != "1":
        idle[:] = False
    holder[PERMANENT_GS_GATEWAY_UAV_ID] = idle[PERMANENT_GS_GATEWAY_UAV_ID] = False
    as_batch = lambda a: torch.as_tensor(a).unsqueeze(0)
    with torch.no_grad():
        result = connectivity(as_batch(pos), as_batch(holder), as_batch(idle), as_batch(holder | idle))
    return float(os.environ.get("UAV_VERIFY_CONN_WEIGHT", "2.0")) * result["share"][0].numpy()


def movement_constraint_penalties(env):
    """Compute post-action C9, C10, and assigned COM range penalties.

    Each task type is averaged independently over its authoritative assigned
    pair population.  C10 is evaluated only after C9 is satisfied and its two
    along-tilt footprint margins are finite.
    """

    c9_values = []
    c10_values = []
    com_values = []
    com_distances_m = []
    c9_satisfied = c9_violated = 0
    c10_satisfied = c10_violated = 0
    com_in_range = com_out_of_range = 0
    # VERIFICATION-ONLY: UAV_VERIFY_C9_MODE=utility replaces the C9 proximity
    # deficit by the sensing-utility deficit 1 - coverage*clip(I,0,1) (0 utility
    # when sensing is invalid). Default keeps the original C9 exactly.
    c9_utility_mode = os.environ.get("UAV_VERIFY_C9_MODE") == "utility"
    # VERIFICATION-ONLY (UAV_VERIFY_FACTORED=1): also return per-UAV FOV sensing
    # utility and per-UAV COM range penalty for the factored-critic prototype.
    factored_mode = os.environ.get("UAV_VERIFY_FACTORED") == "1"
    fov_utility_by_uav = np.zeros(env.num_UAV, dtype=np.float64)
    com_penalty_by_uav = np.zeros(env.num_UAV, dtype=np.float64)
    c9_raw_by_uav = np.zeros(env.num_UAV, dtype=np.float64)
    com_quality_by_uav = np.zeros(env.num_UAV, dtype=np.float64)

    for uav_id in range(env.num_UAV):
        grouped = _tasks_by_type(env, uav_id)
        _assert_unique_target_tasks(uav_id, grouped)
        for task in grouped["FOV"]:
            geometry = fov_task_geometry(env, uav_id, task)
            proximity = float(np.clip(geometry.proximity, 0.0, 1.0))
            utility = (
                fov_sensing_progress(geometry.coverage_ratio, geometry.image_quantity)
                if bool(geometry.sensing_valid_now)
                else 0.0
            )
            fov_utility_by_uav[uav_id] += utility
            if c9_utility_mode:
                c9_values.append(1.0 - utility)
                c9_raw_by_uav[uav_id] += 1.0 - utility
            else:
                c9_values.append(1.0 - proximity)
                c9_raw_by_uav[uav_id] += 1.0 - proximity
            if geometry.model_range_valid:
                c9_satisfied += 1
                edge_distances = vs_c10_edge_distances(
                    geometry, epsilon=TASK_POTENTIAL_NORMALIZATION_EPSILON
                )
                if edge_distances is not None:
                    d_left, d_right = edge_distances
                    target = env.gts[_target_object_id(task, "FOV")]
                    radius = float(getattr(target, "radius", DEFAULT_ROI_RADIUS_M))
                    if (
                        math.isfinite(d_left)
                        and math.isfinite(d_right)
                        and math.isfinite(radius)
                        and radius > 0.0
                    ):
                        coverage_factor = float(
                            np.clip(
                                min(d_left, d_right)
                                / (radius + TASK_POTENTIAL_NORMALIZATION_EPSILON),
                                0.0,
                                1.0,
                            )
                        )
                        c10_values.append(1.0 - coverage_factor)
                        if coverage_factor >= 1.0 - 1e-12:
                            c10_satisfied += 1
                        else:
                            c10_violated += 1
            else:
                c9_violated += 1
        for task in grouped["COM"]:
            sr_id = _target_object_id(task, "COM")
            uav_position = np.asarray(
                env.uav_dict[uav_id].get_position(), dtype=np.float64
            )
            sr_position = np.asarray(
                env.SR_teams[sr_id].get_position(), dtype=np.float64
            )
            distance = float(np.linalg.norm(uav_position - sr_position))
            if not math.isfinite(distance):
                raise ValueError("assigned COM pair has non-finite 3-D distance")
            raw_penalty = float(
                max(0.0, distance - COM_PENALTY_REFERENCE_DISTANCE_M)
                / COM_PENALTY_DISTANCE_SCALE_M
            )
            com_values.append(raw_penalty)
            com_penalty_by_uav[uav_id] += raw_penalty
            if factored_mode:
                com_quality_by_uav[uav_id] += normalized_com_link_quality(env, uav_id, task)
            com_distances_m.append(distance)
            if distance <= S2U_COMMUNICATION_RANGE_M + 1e-9:
                com_in_range += 1
            else:
                com_out_of_range += 1

    def summarize(values):
        total = float(math.fsum(values)) if values else 0.0
        count = len(values)
        return total, total / count if count else 0.0, count

    c9_sum, c9_mean, c9_count = summarize(c9_values)
    c10_sum, c10_mean, c10_count = summarize(c10_values)
    com_sum, com_mean, com_count = summarize(com_values)
    return {
        "c9_penalty_sum": c9_sum,
        "c9_penalty_mean": c9_mean,
        "c9_sample_count": c9_count,
        "c10_penalty_sum": c10_sum,
        "c10_penalty_mean": c10_mean,
        "c10_sample_count": c10_count,
        "com_range_penalty_sum": com_sum,
        "com_range_penalty_mean": com_mean,
        "com_range_weighted_penalty": (
            MOVEMENT_CONSTRAINT_WEIGHT_COM * com_mean
        ),
        "com_range_penalty_weight": MOVEMENT_CONSTRAINT_WEIGHT_COM,
        "com_penalty_reference_distance_m": COM_PENALTY_REFERENCE_DISTANCE_M,
        "com_penalty_distance_scale_m": COM_PENALTY_DISTANCE_SCALE_M,
        "com_range_sample_count": com_count,
        "com_distance_min_m": min(com_distances_m) if com_distances_m else None,
        "com_distance_mean_m": (
            math.fsum(com_distances_m) / len(com_distances_m)
            if com_distances_m
            else None
        ),
        "com_distance_max_m": max(com_distances_m) if com_distances_m else None,
        "c9_satisfied_pair_count": c9_satisfied,
        "c9_violated_pair_count": c9_violated,
        "c10_satisfied_pair_count": c10_satisfied,
        "c10_violated_pair_count": c10_violated,
        "com_in_range_pair_count": com_in_range,
        "com_out_of_range_pair_count": com_out_of_range,
        **(
            {
                "verify_fov_utility_by_uav": fov_utility_by_uav,
                "verify_com_penalty_by_uav": com_penalty_by_uav,
                "verify_com_quality_by_uav": com_quality_by_uav,
                **(
                    {"verify_conn_potential_by_uav": verify_connectivity_potential(
                        env,
                        [bool(_tasks_by_type(env, u)["FOV"] or _tasks_by_type(env, u)["COM"])
                         for u in range(env.num_UAV)],
                    )}
                    if os.environ.get("UAV_VERIFY_PBRS_CONN") == "1"
                    else {}
                ),
                # shares whose sum equals the team mean penalties used by the original reward
                "verify_penalty_share_by_uav": (
                    # UAV_VERIFY_C9_WEIGHT (default 1.0) scales only this training share; the formal
                    # constant stays 1.0 because the checkpoint contract requires it.
                    MOVEMENT_CONSTRAINT_WEIGHT_C9
                    * float(os.environ.get("UAV_VERIFY_C9_WEIGHT", "1.0"))
                    * c9_raw_by_uav / max(len(c9_values), 1)
                    + MOVEMENT_CONSTRAINT_WEIGHT_COM * com_penalty_by_uav / max(len(com_values), 1)
                ),
                # Separate key so UAV_VERIFY_NO_PENALTY (which zeroes the C9/COM shares) does not remove it.
                **(
                    {"verify_conn_penalty_share_by_uav": verify_connectivity_penalty_share(env)}
                    if os.environ.get("UAV_VERIFY_CONN_PENALTY") == "1"
                    else {"verify_conn_penalty_share_by_uav": verify_shared_connectivity_penalty(env)}
                    if os.environ.get("UAV_VERIFY_CONN_PENALTY") == "shared"
                    else {}
                ),
            }
            if factored_mode
            else {}
        ),
    }


def decode_joint_velocity_commands(model, projected_joint_action):
    action = np.asarray(projected_joint_action, dtype=np.float32)
    if action.shape != (JOINT_ACTION_DIM,):
        raise ValueError(f"joint action must have shape ({JOINT_ACTION_DIM},), got {action.shape}")
    commands = np.asarray(
        [
            model.decode_action(action[uav_id * 3 : (uav_id + 1) * 3])
            for uav_id in range(NUM_UAV)
        ],
        dtype=np.float64,
    )
    if commands.shape != (NUM_UAV, 3) or not np.isfinite(commands).all():
        raise RuntimeError("decoded joint velocity command is invalid")
    return commands


def gs_gateway_distance_m(position, gs_position=GROUND_STATION_POSITION_M):
    """Return the finite 3-D GS distance used by the gateway contract."""

    point = np.asarray(position, dtype=np.float64)
    station = np.asarray(gs_position, dtype=np.float64)
    if point.shape != (3,) or station.shape != (3,):
        raise ValueError("gateway and GS positions must each contain three values")
    if not np.isfinite(point).all() or not np.isfinite(station).all():
        raise ValueError("gateway and GS positions must be finite")
    return float(np.linalg.norm(point - station))


def project_gs_gateway_position(
    proposed_position,
    *,
    gs_position=GROUND_STATION_POSITION_M,
    hard_radius_m=GS_GATEWAY_HARD_RADIUS_M,
    min_altitude_m=None,
    max_altitude_m=None,
    env_width_m=None,
    env_height_m=None,
):
    """Apply the authoritative continuous hard-only 3-D GS projection.

    Legal positions are returned unchanged. For an out-of-range position,
    altitude is retained whenever feasible and only the horizontal component
    is shortened to the hard sphere. This avoids naïve radial scaling below
    the UAV minimum altitude.
    """

    point = np.asarray(proposed_position, dtype=np.float64)
    station = np.asarray(gs_position, dtype=np.float64)
    hard = float(hard_radius_m)
    if point.shape != (3,) or station.shape != (3,):
        raise ValueError("gateway and GS positions must each contain three values")
    if not np.isfinite(point).all() or not np.isfinite(station).all():
        raise ValueError("gateway and GS positions must be finite")
    if not np.isfinite(hard) or hard <= 0.0:
        raise ValueError("gateway hard radius must be positive and finite")
    bounds = (min_altitude_m, max_altitude_m, env_width_m, env_height_m)
    bounded = any(value is not None for value in bounds)
    if bounded and any(value is None for value in bounds):
        raise ValueError("gateway feasibility bounds must be provided together")
    if bounded:
        z_min, z_max, width, height = map(float, bounds)
        if (
            not all(math.isfinite(value) for value in (z_min, z_max, width, height))
            or z_min > z_max
            or width < 0.0
            or height < 0.0
            or not 0.0 <= station[0] <= width
            or not 0.0 <= station[1] <= height
        ):
            raise ValueError("gateway feasibility bounds are invalid")
        point = np.asarray(
            (
                np.clip(point[0], 0.0, width),
                np.clip(point[1], 0.0, height),
                np.clip(point[2], z_min, z_max),
            ),
            dtype=np.float64,
        )
    vector = point - station
    distance = float(np.linalg.norm(vector))
    if distance <= hard or distance <= 1e-12:
        return tuple(float(value) for value in point)

    if bounded:
        feasible_z_min = max(z_min, float(station[2]) - hard)
        feasible_z_max = min(z_max, float(station[2]) + hard)
        if feasible_z_min > feasible_z_max:
            raise RuntimeError(
                "gateway altitude bounds do not intersect the hard 3-D sphere"
            )
        projected_z = float(np.clip(point[2], feasible_z_min, feasible_z_max))
    else:
        projected_z = float(station[2] + np.clip(vector[2], -hard, hard))

    vertical = projected_z - float(station[2])
    horizontal_limit = math.sqrt(max(hard**2 - vertical**2, 0.0))
    horizontal_vector = np.asarray(point[:2] - station[:2], dtype=np.float64)
    horizontal_distance = float(np.linalg.norm(horizontal_vector))
    if horizontal_distance <= 1e-12:
        projected_xy = np.asarray(station[:2], dtype=np.float64)
    else:
        projected_xy = (
            station[:2]
            + horizontal_vector
            * (min(horizontal_distance, horizontal_limit) / horizontal_distance)
        )
    projected = np.asarray(
        (projected_xy[0], projected_xy[1], projected_z), dtype=np.float64
    )
    if bounded:
        projected[0] = float(np.clip(projected[0], 0.0, width))
        projected[1] = float(np.clip(projected[1], 0.0, height))
    if not np.isfinite(projected).all():
        raise RuntimeError("gateway projection produced a non-finite position")
    projected_distance = float(np.linalg.norm(projected - station))
    if bounded and (
        not z_min <= projected[2] <= z_max
        or not 0.0 <= projected[0] <= width
        or not 0.0 <= projected[1] <= height
        or projected_distance > hard + 1e-9
    ):
        raise RuntimeError(
            "gateway projection could not satisfy altitude, XY, and 3-D range bounds"
        )
    return tuple(float(value) for value in projected)


def executed_joint_action_from_displacement(
    initial_positions, final_positions, interval_seconds
):
    """Encode actual net displacement for diagnostics in the policy action domain.

    This is deliberately not the movement replay action: replay stores the final
    normalized policy command that was sent to the environment.
    """

    initial = np.asarray(initial_positions, dtype=np.float64)
    final = np.asarray(final_positions, dtype=np.float64)
    duration = float(interval_seconds)
    if initial.shape != (NUM_UAV, 3) or final.shape != (NUM_UAV, 3):
        raise ValueError(f"executed positions must have shape ({NUM_UAV}, 3)")
    if not np.isfinite(initial).all() or not np.isfinite(final).all():
        raise ValueError("executed positions must be finite")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("movement interval must be positive and finite")
    velocity = (final - initial) / duration
    result = np.empty((NUM_UAV, 3), dtype=np.float32)
    for uav_id, (dx, dy, dz) in enumerate(velocity):
        speed = float(np.hypot(dx, dy))
        speed_scalar = speed / 5.0 - 1.0
        vertical_scalar = float(dz) / 2.0
        heading_scalar = 0.0 if speed <= 1e-12 else float(math.atan2(dy, dx) / math.pi)
        if heading_scalar >= 1.0:
            heading_scalar = -1.0
        result[uav_id] = (
            speed_scalar,
            heading_scalar,
            vertical_scalar,
        )
    if not np.isfinite(result).all():
        raise RuntimeError("executed diagnostic action contains NaN or Inf")
    return result.reshape(JOINT_ACTION_DIM)


def policy_command_replay_action(projected_joint_action, movement_mask):
    """Return an independent canonical copy of the command stored in replay.

    The input must already include exploration noise and any LLM bias.  Applying
    the canonical projection again makes the replay boundary explicit and keeps
    heading wrapping and neutral Search-UAV blocks identical to actor/target
    action projection.
    """

    command = project_joint_action(
        projected_joint_action,
        movement_mask=movement_mask,
    )
    if hasattr(command, "detach"):
        command = command.detach().cpu().numpy()
    result = np.asarray(command, dtype=np.float32).reshape(JOINT_ACTION_DIM).copy()
    if not np.isfinite(result).all():
        raise RuntimeError("movement replay policy command contains NaN or Inf")
    return result


def build_velocity_substep_proposals(env, velocity_commands, step_time):
    commands = np.asarray(velocity_commands, dtype=np.float64)
    if commands.shape != (NUM_UAV, 3) or not np.isfinite(commands).all():
        raise ValueError(f"velocity commands must have shape ({NUM_UAV}, 3)")
    step_time = float(step_time)
    if not np.isfinite(step_time) or step_time <= 0.0:
        raise ValueError("movement substep must be positive and finite")
    proposals = []
    for uav_id in range(NUM_UAV):
        proposal = env.uav_dict[uav_id].propose_movement(
            *commands[uav_id],
            step_time=step_time,
            mobility_params=env.mobility_params,
            env_width=env.env_width,
            env_height=env.env_height,
        )
        if uav_id == PERMANENT_GS_GATEWAY_UAV_ID:
            if GS_GATEWAY_PROJECTION_MODE != "gs_3d_hard_only":
                raise RuntimeError(
                    f"unsupported permanent gateway projection mode: "
                    f"{GS_GATEWAY_PROJECTION_MODE}"
                )
            unprojected = tuple(proposal["new_position"])
            projected = project_gs_gateway_position(
                unprojected,
                gs_position=getattr(env, "GS_pos", GROUND_STATION_POSITION_M),
                min_altitude_m=env.uav_dict[uav_id].min_AGL,
                max_altitude_m=env.uav_dict[uav_id].max_AGL,
                env_width_m=env.env_width,
                env_height_m=env.env_height,
            )
            proposal["unprojected_position"] = unprojected
            proposal["new_position"] = projected
            proposal["authoritative_position_projection"] = True
            proposal["minimum_altitude_m"] = float(
                env.uav_dict[uav_id].min_AGL
            )
            proposal["maximum_altitude_m"] = float(
                env.uav_dict[uav_id].max_AGL
            )
            proposal["gateway_projection_applied"] = not np.allclose(
                projected, unprojected, rtol=0.0, atol=1e-12
            )
        proposals.append(proposal)
    return proposals


def build_joint_movement_proposals(
    env, model, projected_joint_action, step_time=1.0
):
    """Compatibility facade for one proposal batch from a joint action."""

    return build_velocity_substep_proposals(
        env,
        decode_joint_velocity_commands(model, projected_joint_action),
        step_time,
    )


def apply_joint_movement_proposals(
    env, proposals, step_time=1.0, *, observation_time_seconds=None
):
    if len(proposals) != NUM_UAV:
        raise ValueError(f"expected {NUM_UAV} movement proposals, got {len(proposals)}")
    energies = []
    for uav_id, proposal in enumerate(proposals):
        energy = env.uav_dict[uav_id].apply_movement_proposal(
            proposal, energy_model=env.energy_model, step_time=step_time
        )
        energies.append(float(energy))
    gateway_distance = gs_gateway_distance_m(
        env.uav_dict[PERMANENT_GS_GATEWAY_UAV_ID].get_position(),
        getattr(env, "GS_pos", GROUND_STATION_POSITION_M),
    )
    if gateway_distance > GS_GATEWAY_HARD_RADIUS_M + 1e-9:
        raise AssertionError(
            "permanent GS gateway left its hard 3-D radius after movement: "
            f"distance_m={gateway_distance}"
        )
    observe_outage = getattr(env, "observe_com_outage_state", None)
    if observe_outage is not None:
        observation_time = float(
            getattr(env, "current_time", 0.0) + float(step_time)
            if observation_time_seconds is None
            else observation_time_seconds
        )
        observe_outage(
            observation_time,
            observation_source="uav_position_substep",
        )
    return np.asarray(energies, dtype=np.float64)
