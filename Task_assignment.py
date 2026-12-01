"""Shared task-assignment strategies for K-KM, KM, and random baselines."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from centralized_movement import (
    fov_quality_transform,
    fov_task_geometry,
)
from experiment_config import (
    ASSIGNMENT_DUMMY_UTILITY,
    FOV_COM_PAIR_MAX_DISTANCE_M,
    PERMANENT_GS_GATEWAY_UAV_ID,
    RESERVED_SEARCH_UAV_IDS,
    SEARCH_COVERAGE_THRESHOLD,
)
from communication_contract import is_within_communication_range
SERVICE_TASK_TYPES = ("FOV", "COM")
FOV_COM_TASK_TYPES = ("FOV", "COM")


@dataclass(frozen=True)
class AssignmentProblem:
    """Finite domain utilities plus the authoritative feasibility mask."""

    uav_ids: tuple[int, ...]
    tasks: tuple[object, ...]
    original_task_indices: tuple[int, ...]
    utility_matrix: np.ndarray
    feasible_mask: np.ndarray
    raw_fov_utility: np.ndarray
    raw_com_utility: np.ndarray
    raw_fov_coverage: np.ndarray | None = None
    raw_fov_image_quality: np.ndarray | None = None


def assignment_fov_pair_geometry(env, uav_id, task):
    """Reuse the movement path's ROI coverage and geometric image quantity."""

    target = task.target_obj
    descriptor = {
        "task_type": "FOV",
        "target_obj_id": int(task.target_obj_id),
        "target_pos": (
            float(target.x),
            float(target.y),
            float(getattr(target, "z", 0.0)),
        ),
    }
    return fov_task_geometry(env, int(uav_id), descriptor)


def assignment_fov_pair_metrics(env, uav_id, task):
    geometry = assignment_fov_pair_geometry(env, uav_id, task)
    return geometry.coverage_ratio, geometry.image_quantity, geometry.sensing_valid_now


def normalize_feasible_values(raw_values, feasible_mask):
    """Normalize one task type by its maximum feasible candidate utility."""

    raw = np.asarray(raw_values, dtype=float)
    feasible = np.asarray(feasible_mask, dtype=bool)
    if raw.shape != feasible.shape:
        raise ValueError("raw utility and feasible mask shapes differ")
    normalized = np.zeros(raw.shape, dtype=float)
    values = raw[feasible]
    if values.size == 0:
        return normalized
    if not np.isfinite(values).all():
        raise ValueError("feasible raw utility contains NaN or Inf")
    maximum = float(values.max())
    if maximum <= np.finfo(float).eps:
        return normalized
    normalized[feasible] = np.clip(values / maximum, 0.0, 1.0)
    return normalized


def fov_com_pair_is_feasible(
    first_task,
    second_task,
    max_distance_m=FOV_COM_PAIR_MAX_DISTANCE_M,
):
    """Allow only symmetric FOV+COM pairs; distance is intentionally ignored."""

    del max_distance_m
    pair = {first_task.task_type, second_task.task_type}
    return pair == {"FOV", "COM"}


def solve_assignment_plan_with_dummies(
    utility_matrix,
    feasible_mask,
    dummy_utility=ASSIGNMENT_DUMMY_UTILITY,
):
    """Return the deterministic real/dummy plan for one assignment round."""

    utility = np.asarray(utility_matrix, dtype=float)
    feasible = np.asarray(feasible_mask, dtype=bool)
    if utility.shape != feasible.shape or utility.ndim != 2:
        raise ValueError("assignment utility and feasible mask must be equal 2-D shapes")
    if not np.isfinite(utility).all():
        raise ValueError("assignment utility matrix must contain only finite values")
    row_count, task_count = utility.shape
    if row_count == 0:
        return []
    solver_cost = np.full((row_count, task_count + row_count), np.inf, dtype=float)
    solver_cost[:, :task_count][feasible] = -utility[feasible]
    solver_cost[:, task_count:] = -float(dummy_utility)
    rows, columns = linear_sum_assignment(solver_cost)
    assignments = list(zip(rows.tolist(), columns.tolist()))
    dummy_rows = sorted(row for row, column in assignments if column >= task_count)
    dummy_columns = sorted(
        column for _row, column in assignments if column >= task_count
    )
    canonical_dummy_by_row = dict(zip(dummy_rows, dummy_columns))
    plan = []
    for row, column in sorted(assignments):
        if column >= task_count:
            canonical_column = canonical_dummy_by_row[row]
            plan.append(
                {
                    "row": row,
                    "task_column": None,
                    "dummy_id": f"dummy_{canonical_column - task_count + 1}",
                }
            )
            continue
        if not feasible[row, column]:
            raise AssertionError("solver selected a task outside the feasible mask")
        plan.append(
            {"row": row, "task_column": column, "dummy_id": None}
        )
    return plan


def solve_assignment_with_dummies(
    utility_matrix,
    feasible_mask,
    dummy_utility=ASSIGNMENT_DUMMY_UTILITY,
):
    """Solve one round without exposing solver sentinels as domain utilities."""

    return [
        (entry["row"], entry["task_column"])
        for entry in solve_assignment_plan_with_dummies(
            utility_matrix,
            feasible_mask,
            dummy_utility=dummy_utility,
        )
        if entry["task_column"] is not None
    ]


class UAVAssigner:
    """Build and solve assignment rounds while preserving one environment flow."""

    def __init__(self, env, *, assignment_rng=None):
        self.env = env
        self.assignment_rng = (
            getattr(env, "assignment_rng", None)
            if assignment_rng is None
            else assignment_rng
        )
        self.assignments = {}
        self.last_round_problems = []

    def assign_tasks(
        self,
        uav_id_list,
        task_list,
        K=3,
        alpha=None,
        beta=None,
        mode="KM",
        strategy=None,
        max_distance_m=None,
        coverage_threshold=None,
    ):
        """Dispatch one centralized assignment strategy.

        ``alpha`` and ``beta`` remain accepted for call compatibility, but no
        weighted FOV/COM mixture is used.
        """

        del alpha, beta
        if strategy is None:
            strategy = "random_one_to_one" if mode == "Random" else "k_km"
        if strategy not in {"k_km", "km", "random_one_to_one"}:
            raise ValueError(f"unknown assignment strategy: {strategy}")
        self._snapshot_tasks = list(task_list)
        del max_distance_m
        coverage_threshold = float(
            SEARCH_COVERAGE_THRESHOLD
            if coverage_threshold is None
            else coverage_threshold
        )
        if strategy == "random_one_to_one":
            self.random_assign_tasks(
                uav_id_list,
                task_list,
                K=K,
                coverage_threshold=coverage_threshold,
            )
        elif strategy == "km":
            self.assign_uav_tasks_k_times(
                uav_id_list,
                task_list,
                K=1,
                coverage_threshold=coverage_threshold,
                candidate_task_types=SERVICE_TASK_TYPES,
            )
        else:
            self.assign_k_km_three_rounds(
                uav_id_list,
                task_list,
                K=K,
                coverage_threshold=coverage_threshold,
            )
        return self.assignments

    def assign_k_km_three_rounds(
        self,
        uav_list,
        task_list,
        *,
        K=3,
        coverage_threshold=SEARCH_COVERAGE_THRESHOLD,
    ):
        """Assign FOV, non-direct COM, then direct COM from one problem.

        The complete problem is normalized once.  In particular, both COM
        rounds select columns from the same normalized COM utility matrix, so
        splitting SR teams by their current S2G reachability cannot rescale
        their scores.  A UAV may hold one FOV and one COM assignment, but the
        COM row quota spans both COM rounds.
        """

        problem = self.build_problem(
            uav_list,
            task_list,
            coverage_threshold=coverage_threshold,
            candidate_task_types=SERVICE_TASK_TYPES,
        )
        self.assignments = {int(uid): [] for uid in uav_list}
        self.last_round_problems = []
        if not problem.tasks:
            return self.assignments
        available = set(problem.original_task_indices)
        round_count = min(max(int(K), 0), 3)

        def column_in_round(task, round_index):
            if round_index == 0:
                return task.task_type == "FOV"
            if task.task_type != "COM":
                return False
            direct = bool(self.env.is_s2g_in_range(int(task.target_obj_id)))
            return (round_index == 2) if direct else (round_index == 1)

        for round_index in range(round_count):
            feasible = problem.feasible_mask.copy()
            for column, (original_index, task) in enumerate(
                zip(problem.original_task_indices, problem.tasks)
            ):
                if (
                    original_index not in available
                    or not column_in_round(task, round_index)
                ):
                    feasible[:, column] = False
            for row, uav_id in enumerate(problem.uav_ids):
                assigned_types = {
                    entry[1] for entry in self.assignments[int(uav_id)]
                }
                if round_index == 0 and "FOV" in assigned_types:
                    feasible[row, :] = False
                if round_index in {1, 2} and "COM" in assigned_types:
                    feasible[row, :] = False

            # Do not call _round_utility here: it intentionally renormalizes a
            # subset and would give the two COM groups different scales.
            utility = problem.utility_matrix.copy()
            self.last_round_problems.append((utility.copy(), feasible.copy()))
            for row, column in solve_assignment_with_dummies(utility, feasible):
                original_index = problem.original_task_indices[column]
                if original_index not in available or not feasible[row, column]:
                    raise AssertionError("assignment result failed post-solve validation")
                task = problem.tasks[column]
                self.assignments[problem.uav_ids[row]].append(
                    (
                        original_index,
                        task.task_type,
                        float(utility[row, column]),
                    )
                )
                available.remove(original_index)
        return self.assignments

    def _candidate_tasks(
        self, task_list, coverage_threshold, candidate_task_types=SERVICE_TASK_TYPES
    ):
        del coverage_threshold
        candidates = []
        for index, task in enumerate(task_list):
            if task.task_type not in FOV_COM_TASK_TYPES:
                continue
            if task.task_type not in candidate_task_types:
                continue
            candidates.append((index, task))
        return candidates

    def build_problem(
        self,
        uav_ids,
        task_list,
        *,
        coverage_threshold=SEARCH_COVERAGE_THRESHOLD,
        candidate_task_types=SERVICE_TASK_TYPES,
    ):
        candidates = self._candidate_tasks(
            task_list, coverage_threshold, candidate_task_types
        )
        uav_ids = tuple(int(uid) for uid in uav_ids)
        original_indices = tuple(index for index, _ in candidates)
        tasks = tuple(task for _, task in candidates)
        shape = (len(uav_ids), len(tasks))
        raw_fov = np.zeros(shape, dtype=float)
        raw_com = np.zeros(shape, dtype=float)
        raw_fov_coverage = np.zeros(shape, dtype=float)
        raw_fov_image_quality = np.zeros(shape, dtype=float)
        fov_feasible = np.zeros(shape, dtype=bool)
        com_feasible = np.zeros(shape, dtype=bool)

        for row, uav_id in enumerate(uav_ids):
            for column, task in enumerate(tasks):
                if task.task_type == "FOV":
                    gt = self.env.gts[int(task.target_obj_id)]
                    if not bool(gt.is_found):
                        continue
                    geometry = assignment_fov_pair_geometry(self.env, uav_id, task)
                    coverage, image_quality = geometry.coverage_ratio, geometry.image_quantity
                    raw_fov_coverage[row, column] = coverage
                    raw_fov_image_quality[row, column] = image_quality
                    raw_fov[row, column] = geometry.pair_score
                    # Assignment can precede flight into valid sensing range.
                    uav = self.env.uav_dict[uav_id]
                    assignment_eligible = bool(
                        np.isfinite(uav.get_position()).all()
                        and np.isfinite(gt.get_position()).all()
                        and uav.min_AGL <= uav.z_u <= uav.max_AGL
                        and uav.z_u > gt.z
                        and math.isfinite(gt.radius) and gt.radius > 0
                    )
                    fov_feasible[row, column] = assignment_eligible
                elif task.task_type == "COM":
                    sr = self.env.SR_teams[int(task.target_obj_id)]
                    if sr.assigned_gt_id is None:
                        continue
                    sr_id = int(task.target_obj_id)
                    uav_position = self.env.uav_dict[int(uav_id)].get_position()
                    sr_position = sr.get_position()
                    raw = (
                        self.env.get_sr_uav_capacity_mbps(uav_id, sr_id)
                        if is_within_communication_range(
                            uav_position, sr_position
                        )
                        else 0.0
                    )
                    if math.isfinite(raw):
                        raw_com[row, column] = raw
                        com_feasible[row, column] = True

        normalized_fov = normalize_feasible_values(raw_fov, fov_feasible)
        normalized_com = normalize_feasible_values(raw_com, com_feasible)
        utility = np.zeros(shape, dtype=float)
        utility[fov_feasible] = normalized_fov[fov_feasible]
        utility[com_feasible] = normalized_com[com_feasible]
        feasible = fov_feasible | com_feasible
        if not np.isfinite(utility).all():
            raise AssertionError("production assignment utility contains NaN or Inf")
        return AssignmentProblem(
            uav_ids=uav_ids,
            tasks=tasks,
            original_task_indices=original_indices,
            utility_matrix=utility,
            feasible_mask=feasible,
            raw_fov_utility=raw_fov,
            raw_com_utility=raw_com,
            raw_fov_coverage=raw_fov_coverage,
            raw_fov_image_quality=raw_fov_image_quality,
        )

    def _round_feasible_mask(
        self,
        problem,
        assignments,
        available_original_indices,
        round_index,
    ):
        feasible = problem.feasible_mask.copy()
        for column, original_index in enumerate(problem.original_task_indices):
            if original_index not in available_original_indices:
                feasible[:, column] = False
        if round_index == 0:
            return feasible
        for row, uav_id in enumerate(problem.uav_ids):
            previous = assignments[uav_id]
            if not previous:
                continue
            if len(previous) >= 2:
                feasible[row, :] = False
                continue
            first_task = self._snapshot_tasks[previous[0][0]]
            for column, candidate in enumerate(problem.tasks):
                feasible[row, column] &= fov_com_pair_is_feasible(
                    first_task,
                    candidate,
                )
        return feasible

    @staticmethod
    def _round_utility(problem, feasible_mask):
        """Normalize each task type over this round's actual candidates."""

        feasible = np.asarray(feasible_mask, dtype=bool)
        if feasible.shape != problem.feasible_mask.shape:
            raise ValueError("round feasibility mask shape is invalid")
        fov_columns = np.asarray(
            [task.task_type == "FOV" for task in problem.tasks], dtype=bool
        )[None, :]
        com_columns = np.asarray(
            [task.task_type == "COM" for task in problem.tasks], dtype=bool
        )[None, :]
        fov_mask = feasible & fov_columns
        com_mask = feasible & com_columns
        utility = normalize_feasible_values(problem.raw_fov_utility, fov_mask)
        utility += normalize_feasible_values(problem.raw_com_utility, com_mask)
        if not np.isfinite(utility).all() or np.any(utility < 0.0) or np.any(utility > 1.0):
            raise AssertionError("round utility escaped the [0,1] contract")
        return utility

    def assign_uav_tasks_k_times(
        self,
        uav_list,
        task_list,
        K=2,
        *,
        max_distance_m=FOV_COM_PAIR_MAX_DISTANCE_M,
        coverage_threshold=SEARCH_COVERAGE_THRESHOLD,
        candidate_task_types=SERVICE_TASK_TYPES,
        initial_assignments=None,
    ):
        del max_distance_m
        rounds = min(max(int(K), 0), 2)
        if initial_assignments is None:
            self.assignments = {int(uid): [] for uid in uav_list}
        else:
            self.assignments = {
                int(uid): list(assignments)
                for uid, assignments in initial_assignments.items()
            }
            for uid in uav_list:
                self.assignments.setdefault(int(uid), [])
        problem = self.build_problem(
            uav_list,
            task_list,
            coverage_threshold=coverage_threshold,
            candidate_task_types=candidate_task_types,
        )
        available = set(problem.original_task_indices)
        self.last_round_problems = []
        for round_index in range(rounds):
            if not available or not problem.tasks:
                break
            feasible = self._round_feasible_mask(
                problem,
                self.assignments,
                available,
                round_index,
            )
            round_utility = self._round_utility(problem, feasible)
            self.last_round_problems.append((round_utility.copy(), feasible.copy()))
            for row, column in solve_assignment_with_dummies(
                round_utility,
                feasible,
            ):
                original_index = problem.original_task_indices[column]
                if original_index not in available or not feasible[row, column]:
                    raise AssertionError("assignment result failed post-solve validation")
                task = problem.tasks[column]
                self.assignments[problem.uav_ids[row]].append(
                    (
                        original_index,
                        task.task_type,
                        float(round_utility[row, column]),
                    )
                )
                available.remove(original_index)
        return self.assignments

    def _random_pair_is_feasible(self, uav_id, task):
        """Evaluate assignment eligibility without computing assignment utility."""

        uav = self.env.uav_dict[int(uav_id)]
        if task.task_type == "FOV":
            gt = self.env.gts[int(task.target_obj_id)]
            return bool(
                gt.is_found
                and np.isfinite(uav.get_position()).all()
                and np.isfinite(gt.get_position()).all()
                and uav.min_AGL <= uav.z_u <= uav.max_AGL
                and uav.z_u > gt.z
                and math.isfinite(gt.radius)
                and gt.radius > 0
            )
        if task.task_type == "COM":
            sr = self.env.SR_teams[int(task.target_obj_id)]
            return bool(
                sr.assigned_gt_id is not None
                and np.isfinite(uav.get_position()).all()
                and np.isfinite(sr.get_position()).all()
            )
        return False

    def random_assign_tasks(
        self,
        uav_list,
        task_list,
        K=2,
        *,
        coverage_threshold=SEARCH_COVERAGE_THRESHOLD,
    ):
        """Run seeded randomized greedy FOV then COM feasibility-only rounds."""

        del coverage_threshold
        if self.assignment_rng is None:
            raise RuntimeError("random assignment requires an explicit RNG")
        self.assignments = {int(uid): [] for uid in uav_list}
        self.last_round_problems = []
        rounds = min(max(int(K), 0), 2)
        typed_rounds = SERVICE_TASK_TYPES[:rounds]
        uav_ids = tuple(int(uid) for uid in uav_list)
        for task_type in typed_rounds:
            candidates = self._candidate_tasks(
                task_list,
                SEARCH_COVERAGE_THRESHOLD,
                candidate_task_types=(task_type,),
            )
            task_indices = tuple(index for index, _task in candidates)
            tasks = tuple(task for _index, task in candidates)
            feasible = np.asarray(
                [
                    [self._random_pair_is_feasible(uav_id, task) for task in tasks]
                    for uav_id in uav_ids
                ],
                dtype=bool,
            ).reshape((len(uav_ids), len(tasks)))
            # Keep round diagnostics structurally compatible without evaluating
            # FOV/COM utility: zeros are selection-neutral placeholders.
            self.last_round_problems.append(
                (np.zeros(feasible.shape, dtype=float), feasible.copy())
            )
            available = set(task_indices)
            rows = list(range(len(uav_ids)))
            self.assignment_rng.shuffle(rows)
            for row in rows:
                choices = [col for col, idx in enumerate(task_indices)
                           if feasible[row, col] and idx in available]
                if not choices:
                    continue
                column = int(self.assignment_rng.choice(choices))
                index = task_indices[column]
                self.assignments[uav_ids[row]].append((index, task_type, 0.0))
                available.remove(index)
        return self.assignments

    def build_uav_tasks_from_assignment(self):
        """Materialize explicit assignments plus phase fallback behavior."""

        snapshot = getattr(self, "_snapshot_tasks", self.env.task_list)
        coverage_threshold = float(
            getattr(
                self.env,
                "search_coverage_threshold",
                SEARCH_COVERAGE_THRESHOLD,
            )
        )
        search_active = (
            not bool(getattr(self.env, "_search_phase_over", False))
            and float(np.asarray(self.env.visited_bitmap, dtype=bool).mean())
            < coverage_threshold
        )
        self.env.multi_tasks = {}
        for uav_id in range(self.env.num_UAV):
            assigned = self.assignments.get(uav_id, [])
            uav = self.env.uav_dict[uav_id]
            entries = []
            if uav_id == PERMANENT_GS_GATEWAY_UAV_ID and assigned:
                raise AssertionError(
                    "permanent GS gateway entered FOV/COM service assignment"
                )
            for task_index, task_type, _ in assigned:
                task = snapshot[task_index]
                if task_type == "FOV":
                    target = self.env.gts[int(task.target_obj_id)]
                    position = target.get_position()
                    target_object_id = int(task.target_obj_id)
                elif task_type == "COM":
                    target = self.env.SR_teams[int(task.target_obj_id)]
                    position = target.get_position()
                    target_object_id = int(task.target_obj_id)
                else:
                    raise AssertionError(f"non-candidate task was assigned: {task_type}")
                entries.append(
                    {
                        "task_type": task_type,
                        "target_id": int(task_index),
                        "target_obj_id": target_object_id,
                        **(
                            {"target_pos": tuple(position)}
                            if position is not None
                            else {}
                        ),
                    }
                )
            if uav_id == PERMANENT_GS_GATEWAY_UAV_ID:
                entries.append(
                    {
                        "task_type": "Search" if search_active else "Hovering",
                        "target_id": None,
                        "target_obj_id": int(uav_id),
                        "target_pos": tuple(uav.get_position()),
                        "reserved_search": bool(search_active),
                        "permanent_gs_gateway": True,
                    }
                )
            elif search_active and uav_id in tuple(
                getattr(self.env, "reserved_search_uav_ids", RESERVED_SEARCH_UAV_IDS)
            ):
                if entries:
                    raise AssertionError("reserved Search UAV entered service assignment")
                entries.append(
                    {
                        "task_type": "Search",
                        "target_id": None,
                        "target_obj_id": int(uav_id),
                        "target_pos": tuple(uav.get_position()),
                        "reserved_search": True,
                    }
                )
            elif not entries:
                fallback_type = "Search" if search_active else "Hovering"
                entries.append(
                    {
                        "task_type": fallback_type,
                        "target_id": None,
                        "target_obj_id": int(uav_id),
                        "target_pos": tuple(uav.get_position()),
                        "phase_fallback": True,
                    }
                )
            self.env.multi_tasks[uav_id] = entries
            if not search_active and any(
                entry["task_type"] == "Search" for entry in entries
            ):
                raise AssertionError("Search assignment created after coverage release")
            primary = sorted(
                entries,
                key=lambda item: (
                    {"FOV": 0, "COM": 1, "Search": 2, "Hovering": 3}[
                        item["task_type"]
                    ],
                    -1 if item.get("target_obj_id") is None else item["target_obj_id"],
                ),
            )[0]
            uav.active_task_index = 0
            uav.task_type = primary["task_type"]
            uav.assigned_target_id = primary["target_id"]
            uav.target_position = primary.get("target_pos")


class Task:
    def __init__(self, task_id, task_type, target_obj, target_obj_id):
        self.task_id = task_id
        self.task_type = task_type
        self.target_obj = target_obj
        self.target_obj_id = target_obj_id
        self.target_type = None if target_obj is None else type(target_obj).__name__
        self.is_assigned = False
