"""Read-only accounting of the actual Dinkelbach movement reward step records.

The online scalar is authoritative. References rescore the same physical
outcomes into separate fields; they never replace the observed reward label.
"""

import math
import operator

import numpy as np

from experiment_config import (
    MOVEMENT_CONSTRAINT_WEIGHT_C9,
    MOVEMENT_CONSTRAINT_WEIGHT_C10,
    MOVEMENT_CONSTRAINT_WEIGHT_COM,
)


SCHEMA_VERSION = "movement-diagnosis-reward-v1"
_GEOMETRY_WEIGHTS = {
    "c9": float(MOVEMENT_CONSTRAINT_WEIGHT_C9),
    "c10": float(MOVEMENT_CONSTRAINT_WEIGHT_C10),
    "com": float(MOVEMENT_CONSTRAINT_WEIGHT_COM),
}
_TERMS = (
    "benefit_mbits", "energy_term", "c9_term", "c10_term", "com_term",
    "delay_term", "llm_term", "potential_term", "intrinsic_term",
)


def _number(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _count(value, name):
    result = int(value)
    if isinstance(value, bool) or result != value or result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


def _close(left, right):
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-9)


def _verify(record, key, expected):
    if key in record and not _close(_number(record[key], key), expected):
        raise ValueError(f"step record {key} disagrees with its raw components")


def _replay_float32(parts):
    """Mirror ReplayBufferJoint's dtype/order, for the stated frozen parameters.

    Current RND bonuses cannot be recovered from a collection-time bonus alone;
    the corresponding full replay scalar is deliberately left unavailable.
    """

    if parts["intrinsic_term"] != 0.0:
        return None
    a = lambda key: np.asarray([parts[key]], dtype=np.float32)
    objective = a("complete_mbits") - parts["lambda_ee"] * a("energy_j")
    penalty = (
        parts["c9_weight"] * a("c9_raw_mean")
        + parts["com_weight"] * a("com_raw_mean")
    )
    if parts["c10_weight"] != 0.0:
        penalty = penalty + parts["c10_weight"] * a("c10_raw_mean")
    reward = objective - penalty
    if parts["delay_cost_enabled"]:
        reward = reward - parts["mu_delay"] * (
            a("deadline_violated") / parts["cost_scale_packets"]
        )
    if parts["llm_beta"] != 0.0:
        reward = reward + parts["llm_beta"] * a("llm_raw")
    if parts["potential_term"] != 0.0:
        reward = reward + a("potential_term")
    return float(reward.astype(np.float32, copy=False)[0])


def record_to_reward_components(record, reference=None):
    """Audit one actual reward_step_record; return flat scalar components.

    This diagnostic targets the A/D Dinkelbach path. Penalty deductions and
    shaping come from the live step record, including C10's enabled flag.
    ``reference`` may override lambda_ee, mu_delay, cost_scale_packets,
    delay_cost_enabled, and effective ``weights`` (c9/c10/com or com_range).
    Such values produce reference_* fields only: this is offline rescoring of
    unchanged behavior, not a new rollout or a claim about a trained policy.
    """

    if record.get("reward_mode", "dinkelbach") != "dinkelbach":
        raise ValueError("movement diagnosis accounting requires Dinkelbach reward")
    p = {
        "complete_mbits": _number(record["B_Mbit"], "B_Mbit"),
        "energy_j": _number(record["E_move_J"], "E_move_J"),
        "lambda_ee": _number(record["lambda_EE"], "lambda_EE"),
        "mu_delay": _number(record["mu_delay"], "mu_delay"),
        "cost_scale_packets": _number(record["delay_cost_scale_packets"], "delay_cost_scale_packets"),
        "deadline_eligible": _count(record["deadline_eligible_count"], "deadline_eligible_count"),
        "deadline_violated": _count(record["deadline_violated_count"], "deadline_violated_count"),
        "delay_cost_enabled": bool(record.get("td3_delay_cost_enabled", True)),
        "llm_raw": _number(record["llm_extra_reward"], "llm_extra_reward"),
        "llm_beta": _number(record["llm_reward_beta"], "llm_reward_beta"),
        "llm_term": _number(record["llm_extra_reward_weighted"], "llm_extra_reward_weighted"),
        "potential_term": _number(record["potential_shaping"], "potential_shaping"),
        "intrinsic_term": _number(record["rnd_weighted_bonus"], "rnd_weighted_bonus"),
        "reward_actual": _number(record["final_training_reward"], "final_training_reward"),
        "terminal": bool(record["terminal"]),
    }
    if p["complete_mbits"] < 0 or p["energy_j"] < 0 or p["mu_delay"] < 0:
        raise ValueError("B, energy, and mu_delay must be nonnegative")
    if p["cost_scale_packets"] <= 0 or p["deadline_violated"] > p["deadline_eligible"]:
        raise ValueError("invalid delay cost scale or deadline counts")
    if "movement_interval_index" in record:
        p["movement_interval_index"] = _count(record["movement_interval_index"], "movement_interval_index")
    elif "movement_step" in record:
        p["movement_interval_index"] = _count(record["movement_step"], "movement_step")
    for name in ("c9", "c10", "com"):
        item = record["penalties"][name]
        raw = _number(item["raw"], f"{name}.raw")
        configured = _number(item["configured_weight"], f"{name}.configured_weight")
        deduction = _number(item["deduction"], f"{name}.deduction")
        if raw < 0 or not _close(configured, _GEOMETRY_WEIGHTS[name]):
            raise ValueError(f"{name} record differs from the current geometry contract")
        effective = configured if bool(item["enabled"]) else 0.0
        if not _close(deduction, effective * raw):
            raise ValueError(f"{name} deduction disagrees with weight/enabled/raw")
        p[f"{name}_raw_mean"] = raw
        p[f"{name}_configured_weight"] = configured
        p[f"{name}_weight"] = effective
        p[f"{name}_term"] = -deduction
        _verify(record, f"{name}_raw_mean", raw)
    p["benefit_mbits"] = p["complete_mbits"]
    p["energy_term"] = -p["lambda_ee"] * p["energy_j"]
    p["normalized_delay_cost"] = p["deadline_violated"] / p["cost_scale_packets"]
    p["delay_term"] = -p["mu_delay"] * p["normalized_delay_cost"] if p["delay_cost_enabled"] else 0.0
    for key, expected in (
        ("normalized_delay_cost", p["normalized_delay_cost"]),
        ("weighted_delay_cost", -p["delay_term"]),
        ("lambda_EE_times_E_move", -p["energy_term"]),
        ("ee_objective_term", p["benefit_mbits"] + p["energy_term"]),
        ("reward_before_constraint_penalties", p["benefit_mbits"] + p["energy_term"]),
        ("applied_constraint_penalty", -sum(p[f"{name}_term"] for name in _GEOMETRY_WEIGHTS)),
        ("llm_extra_reward_weighted", p["llm_beta"] * p["llm_raw"]),
    ):
        _verify(record, key, expected)
    p["reward_reconstructed"] = math.fsum(p[key] for key in _TERMS)
    p["reward_before_processing"] = p["reward_reconstructed"]
    p["reconciliation_residual"] = p["reward_actual"] - p["reward_reconstructed"]
    p["reconciliation_tolerance"] = 1e-9 + 1e-10 * math.fsum(abs(p[key]) for key in _TERMS)
    p["reconciliation_passed"] = abs(p["reconciliation_residual"]) <= p["reconciliation_tolerance"]
    p["reward_scaling_factor"] = 1.0
    p["reward_clipping_applied"] = False
    p["reward_replay_float32_reconstructed"] = _replay_float32(p)
    p["replay_intrinsic_requires_runtime"] = p["intrinsic_term"] != 0.0
    # This online alias is not substituted for reward_actual or a later replay
    # reward reconstructed with different lambda/mu parameters.
    _verify(record, "final_replay_reward", p["reward_actual"])
    _verify(record, "movement_reward_after_constraints", math.fsum(p[k] for k in _TERMS[:6]))
    if reference is not None:
        q = dict(p)
        for key in ("lambda_ee", "mu_delay", "cost_scale_packets"):
            if key in reference:
                q[key] = _number(reference[key], f"reference.{key}")
        if q["mu_delay"] < 0 or q["cost_scale_packets"] <= 0:
            raise ValueError("invalid reference delay multiplier or scale")
        q["delay_cost_enabled"] = bool(reference.get("delay_cost_enabled", p["delay_cost_enabled"]))
        for name, value in reference.get("weights", {}).items():
            name = "com" if name == "com_range" else name
            if name not in _GEOMETRY_WEIGHTS:
                raise ValueError(f"unknown reference geometry weight: {name}")
            value = _number(value, f"reference.weights.{name}")
            if value < 0:
                raise ValueError("reference geometry weights must be nonnegative")
            q[f"{name}_weight"] = value
        q["energy_term"] = -q["lambda_ee"] * q["energy_j"]
        q["normalized_delay_cost"] = q["deadline_violated"] / q["cost_scale_packets"]
        q["delay_term"] = -q["mu_delay"] * q["normalized_delay_cost"] if q["delay_cost_enabled"] else 0.0
        for name in _GEOMETRY_WEIGHTS:
            q[f"{name}_term"] = -q[f"{name}_weight"] * q[f"{name}_raw_mean"]
        for key in (*_TERMS, "lambda_ee", "mu_delay", "cost_scale_packets", "delay_cost_enabled", "c9_weight", "c10_weight", "com_weight"):
            p[f"reference_{key}"] = q[key]
        p["reference_reward_reconstructed"] = math.fsum(q[key] for key in _TERMS)
        p["reference_reward_replay_float32_reconstructed"] = _replay_float32(q)
    return p


def summarize_discounted_records(records, gamma, start_step=0):
    """Sum one episode/tail; first included interval has exponent zero.

    start_step is an absolute, zero-based movement interval. Raw step records
    before it are excluded. Input intervals must then be contiguous, and a
    terminal marker may only occur at the end. No critic tail estimate is used.
    """

    gamma = _number(gamma, "gamma")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between zero and one")
    try:
        start_step = operator.index(start_step)
    except TypeError as exc:
        raise ValueError("start_step must be a nonnegative integer") from exc
    if start_step < 0:
        raise ValueError("start_step must be a nonnegative integer")
    rows = []
    for offset, record in enumerate(records):
        row = record if "reward_actual" in record else record_to_reward_components(record)
        interval = int(row.get("movement_interval_index", offset))
        if interval >= start_step:
            rows.append((interval, row))
    if not rows:
        raise ValueError("no movement reward records at or after start_step")
    if [step for step, _ in rows] != list(range(start_step, start_step + len(rows))):
        raise ValueError("reward records must be contiguous from start_step")
    if any(row["terminal"] for _, row in rows[:-1]):
        raise ValueError("reward records cross an episode terminal boundary")
    total_keys = (
        "complete_mbits", "energy_j", *_TERMS, "deadline_eligible",
        "deadline_violated", "c9_raw_mean", "c10_raw_mean", "com_raw_mean",
        "reward_actual", "reward_reconstructed", "reconciliation_residual",
    )
    result = {key: math.fsum(row[key] for _, row in rows) for key in total_keys}
    result.update({
        "gamma": gamma,
        "start_step": start_step,
        "step_count": len(rows),
        "reward_sum": result["reward_actual"],
        "discounted_return": math.fsum(gamma ** (step - start_step) * row["reward_actual"] for step, row in rows),
        "discounted_return_reconstructed": math.fsum(gamma ** (step - start_step) * row["reward_reconstructed"] for step, row in rows),
        "terminal_count": sum(bool(row["terminal"]) for _, row in rows),
        "last_terminal": bool(rows[-1][1]["terminal"]),
        "bootstrap_allowed_at_end": not bool(rows[-1][1]["terminal"]),
        "reconciliation_max_abs_residual": max(abs(row["reconciliation_residual"]) for _, row in rows),
        "all_steps_reconciled": all(row["reconciliation_passed"] for _, row in rows),
    })
    parameter_keys = (
        "lambda_ee", "mu_delay", "cost_scale_packets", "delay_cost_enabled",
        "c9_weight", "c10_weight", "com_weight", "llm_beta",
    )
    result["reward_parameters_frozen"] = all(
        all(row[key] == rows[0][1][key] for key in parameter_keys)
        for _, row in rows
    )
    for key in ("lambda_ee", "mu_delay", "cost_scale_packets"):
        result[f"{key}_min"] = min(row[key] for _, row in rows)
        result[f"{key}_max"] = max(row[key] for _, row in rows)
    replay_values = [row["reward_replay_float32_reconstructed"] for _, row in rows]
    result["discounted_return_replay_float32"] = (
        math.fsum(gamma ** (step - start_step) * value for (step, _), value in zip(rows, replay_values))
        if all(value is not None for value in replay_values) else None
    )
    if all("reference_reward_reconstructed" in row for _, row in rows):
        for key in _TERMS:
            result[f"reference_{key}"] = math.fsum(row[f"reference_{key}"] for _, row in rows)
        result["reference_reward_sum"] = math.fsum(row["reference_reward_reconstructed"] for _, row in rows)
        result["reference_discounted_return"] = math.fsum(gamma ** (step - start_step) * row["reference_reward_reconstructed"] for step, row in rows)
        reference_keys = [f"reference_{key}" for key in parameter_keys if key != "llm_beta"]
        result["reference_parameters_frozen"] = all(
            all(row[key] == rows[0][1][key] for key in reference_keys)
            for _, row in rows
        )
    return result
