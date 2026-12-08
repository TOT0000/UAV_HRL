import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from HRL_task_aware import TrainingConfig
from Simulator import Simulator
from experiment_config import (
    DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    TASK_REASSIGNMENT_TRIGGER_MODES,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
)
from paper_evaluation import (
    _evaluation_config_fingerprint,
    _resolve_reassignment_evaluation_settings as _resolve_paper_settings,
)
from run_experiment import (
    _resolve_evaluation_task_reassignment_settings,
    _restore_resume_task_reassignment_mode,
    build_parser,
    main,
)
from run_paper_evaluation import build_parser as build_paper_parser
from scenario_manifest import generate_manifest


def _periodic_env(interval=30):
    env = Simulator.__new__(Simulator)
    env.task_reassignment_trigger_mode = (
        TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
    )
    env.task_reassignment_interval_seconds = int(interval)
    env._last_periodic_reassignment_schedule_seconds = None
    return env


def _boundary_env(interval=30):
    env = _periodic_env(interval)
    env.sr_update_seconds = 1.0
    env.need_reassign = False
    env.search_release_reassignment_pending = False
    env.pending_assignment_events = []
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._observe_reassignment_performance = mock.Mock(
        side_effect=lambda now: {
            "time_seconds": float(now),
            "status": "insufficient_history",
            "observed_degradation_reasons": [],
        }
    )
    env._performance_trigger_from_observation = mock.Mock(return_value=None)
    env.assign_tasks = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock()
    return env


def test_origin_anchored_schedule_fires_at_30_60_90_and_consumes_once():
    env = _periodic_env()

    assert env._periodic_reassignment_trigger(25.0) is None
    first = env._periodic_reassignment_trigger(30.0)
    assert first == {
        "event": "fixed_interval_reassignment",
        "time_seconds": 30.0,
        "scheduled_time_seconds": 30.0,
        "interval_seconds": 30,
        "schedule_index": 1,
    }
    assert env._periodic_reassignment_trigger(30.0) is None
    assert env._periodic_reassignment_trigger(59.0) is None
    assert env._periodic_reassignment_trigger(60.0)["schedule_index"] == 2
    assert env._periodic_reassignment_trigger(90.0)["schedule_index"] == 3


def test_new_roi_at_25_does_not_shift_periodic_boundary_at_30():
    env = _boundary_env()
    env.need_reassign = True
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 25.0, "roi_id": 7}
    ]

    assert env.prepare_next_movement_interval(25) is True
    assert env.assign_tasks.call_count == 1
    assert "trigger" not in env.assign_tasks.call_args.kwargs

    env.need_reassign = False
    env.pending_assignment_events = []
    assert env.prepare_next_movement_interval(30) is True
    trigger = env.assign_tasks.call_args.kwargs["trigger"]
    assert trigger["event"] == "fixed_interval_reassignment"
    assert trigger["scheduled_time_seconds"] == pytest.approx(30.0)


def test_twenty_second_schedule_stays_at_40_after_new_roi_at_25():
    env = _boundary_env(interval=20)
    # Consume the first origin-anchored occurrence.
    assert env.prepare_next_movement_interval(20) is True
    assert env.assign_tasks.call_args.kwargs["trigger"][
        "scheduled_time_seconds"
    ] == pytest.approx(20.0)

    env.need_reassign = True
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 25.0, "roi_id": 7}
    ]
    assert env.prepare_next_movement_interval(25) is True
    assert "trigger" not in env.assign_tasks.call_args.kwargs

    env.need_reassign = False
    env.pending_assignment_events = []
    assert env.prepare_next_movement_interval(40) is True
    assert env.assign_tasks.call_args.kwargs["trigger"][
        "scheduled_time_seconds"
    ] == pytest.approx(40.0)


def test_same_boundary_new_roi_and_periodic_are_one_assignment_with_both_reasons():
    env = _periodic_env()
    env.current_time = 30.0
    env.active_episode_index = 0
    env.num_UAV = 1
    env.multi_tasks = {0: []}
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 30.0, "roi_id": 2}
    ]
    env.assignment_invocations = 1
    env.assignment_history = []
    env.task_list = []
    env.count_found_targets = lambda: 1
    env.observe_com_outage_state = mock.Mock()
    env.assignment_metadata = mock.Mock(return_value={})
    env._performance_reassignment_samples = []
    trigger = env._periodic_reassignment_trigger(30.0)

    env._commit_assignment(
        SimpleNamespace(
            _snapshot_tasks=[],
            build_uav_tasks_from_assignment=mock.Mock(),
        ),
        trigger=trigger,
        performance_observation={
            "time_seconds": 30.0,
            "status": "insufficient_history",
            "observed_degradation_reasons": [],
        },
        assignment_time_seconds=30.0,
    )

    assert env.assignment_invocations == 2
    assert env.assignment_history[-1]["trigger_reasons"] == [
        "new_roi_discovered",
        "fixed_interval_reassignment",
    ]
    assert env.assignment_history[-1]["pair_changes"] == []
    # An unchanged assignment still consumes the 30-second occurrence and
    # leaves the origin-anchored 60-second occurrence intact.
    assert env._periodic_reassignment_trigger(30.0) is None
    assert env._periodic_reassignment_trigger(60.0)[
        "scheduled_time_seconds"
    ] == pytest.approx(60.0)


@pytest.mark.parametrize("value", [None, 0, -1, 2.5, "not-a-number", True])
def test_periodic_interval_rejects_missing_or_non_positive_integer(value):
    with pytest.raises(ValueError, match="positive integer|requires"):
        TrainingConfig(
            total_episodes=1,
            task_reassignment_trigger_mode=(
                TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
            ),
            task_reassignment_interval_seconds=value,
        )


def test_interval_is_rejected_for_other_modes_and_cli_reports_invalid_values():
    assert DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE == "new_roi_only"
    assert set(TASK_REASSIGNMENT_TRIGGER_MODES) == {
        "new_roi_only",
        "new_roi_periodic",
        "performance_degradation",
        "sustained_com_outage",
    }
    with pytest.raises(ValueError, match="only valid"):
        TrainingConfig(
            total_episodes=1,
            task_reassignment_interval_seconds=30,
        )
    parser = build_parser()
    for invalid in ("0", "-2", "1.5"):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "td3_dinkelbach",
                    "--task-reassignment-trigger-mode",
                    "new_roi_periodic",
                    "--task-reassignment-interval-seconds",
                    invalid,
                ]
            )
    paper_args = build_paper_parser().parse_args(
        [
            "td3_dinkelbach",
            "--run-dir",
            "run",
            "--suite",
            "fixed_roi",
            "--task-reassignment-trigger-mode",
            "new_roi_periodic",
            "--task-reassignment-interval-seconds",
            "30",
        ]
    )
    assert paper_args.task_reassignment_interval_seconds == 30
    with pytest.raises(SystemExit):
        build_paper_parser().parse_args(
            [
                "td3_dinkelbach",
                "--run-dir",
                "run",
                "--suite",
                "fixed_roi",
                "--task-reassignment-interval-seconds",
                "0",
            ]
        )


def test_resume_restores_periodic_settings_and_rejects_conflicts():
    resolved = {
        "task_reassignment_trigger_mode": "new_roi_periodic",
        "task_reassignment_interval_seconds": 30,
        "training_config": {
            "total_episodes": 2,
            "task_reassignment_trigger_mode": "new_roi_periodic",
            "task_reassignment_interval_seconds": 30,
        },
    }

    assert _restore_resume_task_reassignment_mode(resolved) == (
        TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
    )
    assert _restore_resume_task_reassignment_mode(
        resolved, "new_roi_periodic", 30
    ) == TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
    with pytest.raises(RuntimeError, match="interval conflicts"):
        _restore_resume_task_reassignment_mode(
            resolved, "new_roi_periodic", 60
        )
    with pytest.raises(RuntimeError, match="mode conflicts"):
        _restore_resume_task_reassignment_mode(
            resolved, "new_roi_only"
        )


def test_evaluation_restores_periodic_settings_and_allows_explicit_override():
    resolved = {
        "training_config": {
            "task_reassignment_trigger_mode": "new_roi_periodic",
            "task_reassignment_interval_seconds": 30,
        }
    }
    assert _resolve_evaluation_task_reassignment_settings(resolved) == (
        "new_roi_periodic",
        30,
    )
    assert _resolve_evaluation_task_reassignment_settings(
        resolved,
        requested_mode="new_roi_only",
    ) == ("new_roi_only", None)
    assert _resolve_evaluation_task_reassignment_settings(
        resolved,
        requested_mode="new_roi_periodic",
    ) == ("new_roi_periodic", 30)

    assert _resolve_paper_settings(
        {"checkpoint": "historical-model", "resolved": {}},
    ) == ("sustained_com_outage", None)
    assert _resolve_paper_settings(
        {"checkpoint": "historical-model", "resolved": {}},
        requested_mode="new_roi_periodic",
        requested_interval_seconds=30,
    ) == ("new_roi_periodic", 30)


def test_periodic_interval_changes_evaluation_fingerprint_reproducibly():
    manifest = generate_manifest("test", 20260817, 1, num_gt=4)
    point = {"point_id": "roi_4", "fixed_num_gt": 4, "overrides": {}}

    first = _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode="new_roi_periodic",
        task_reassignment_interval_seconds=30,
    )
    same = _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode="new_roi_periodic",
        task_reassignment_interval_seconds=30,
    )
    other = _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode="new_roi_periodic",
        task_reassignment_interval_seconds=60,
    )
    assert first == same
    assert first != other


def test_ours_train_resume_and_evaluate_restore_periodic_schedule():
    temp_dir = tempfile.TemporaryDirectory(prefix="uav-periodic-")
    output = Path(temp_dir.name) / "r"
    train_command = [
        "td3_dinkelbach",
        "--episodes",
        "1",
        "--episode-seconds",
        "2",
        "--checkpoint-interval",
        "1",
        "--roi-count",
        "2",
        "--seed",
        "20260817",
        "--output-root",
        str(output),
        "--task-reassignment-trigger-mode",
        "new_roi_periodic",
        "--task-reassignment-interval-seconds",
        "1",
    ]
    assert main(train_command) == 0
    run_dir = next((output / "td3_dinkelbach").iterdir())
    full_checkpoint = torch.load(
        run_dir / "checkpoints" / "full" / "ep_0001" / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert full_checkpoint["formal_config"][
        "task_reassignment_trigger_mode"
    ] == "new_roi_periodic"
    assert full_checkpoint["formal_config"][
        "task_reassignment_interval_seconds"
    ] == 1

    assert main(["resume", str(run_dir), "--target-episodes", "2"]) == 0
    resolved = json.loads(
        (run_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    assert resolved["task_reassignment_trigger_mode"] == "new_roi_periodic"
    assert resolved["task_reassignment_interval_seconds"] == 1
    events = [
        json.loads(line)
        for line in (run_dir / "task_reassignment_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    for episode in (1, 2):
        episode_events = [row for row in events if row["episode"] == episode]
        assert [row["time_seconds"] for row in episode_events] == [0.0, 1.0]
        assert "fixed_interval_reassignment" in episode_events[1][
            "trigger_reasons"
        ]
        trigger = next(
            trigger
            for trigger in episode_events[1]["triggers"]
            if trigger["event"] == "fixed_interval_reassignment"
        )
        assert trigger["scheduled_time_seconds"] == pytest.approx(1.0)
        assert trigger["interval_seconds"] == 1
        assert episode_events[1]["scheduled_time_seconds"] == pytest.approx(1.0)
    # A two-second episode has no terminal assignment at time 2.
    assert all(row["time_seconds"] < 2.0 for row in events)

    assert main(
        [
            "evaluate",
            str(run_dir),
            "--checkpoint-episode",
            "2",
            "--episodes",
            "1",
            "--episode-seconds",
            "2",
            "--smoke",
        ]
    ) == 0
    evaluation_dir = next((run_dir / "evaluation" / "ep_2").iterdir())
    metadata = json.loads(
        (evaluation_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["task_reassignment_trigger_mode"] == "new_roi_periodic"
    assert metadata["task_reassignment_interval_seconds"] == 1
    episode_row = json.loads(
        (evaluation_dir / "per_episode.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert episode_row["task_reassignment_trigger_mode"] == "new_roi_periodic"
    assert episode_row["task_reassignment_interval_seconds"] == 1
    evaluation_events = [
        json.loads(line)
        for line in (evaluation_dir / "task_reassignment_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [
        event["time_seconds"] for event in evaluation_events
    ] == [0.0, 1.0]
