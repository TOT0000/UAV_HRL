import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from HRL_task_aware import TrainingConfig
from Packet_scheduler_v1 import PacketEngine
from experiment_config import MethodSpec, effective_training_config
from routing_modes import (
    DEFAULT_ROUTING_MODE, resolve_routing_guard, restore_resume_routing_mode,
    saved_routing_mode,
)
from run_experiment import build_parser, main
from training_checkpoint import _validate_formal_config


def _env():
    positions = [(100., 0., 0.), (200., 0., 0.), (300., 0., 0.)]
    return SimpleNamespace(
        num_UAV=3, GS_ID=3, GS_pos=(0., 0., 0.),
        uav_dict={i: SimpleNamespace(get_position=lambda p=p: p)
                  for i, p in enumerate(positions)},
        get_routing_action_mask=lambda i: np.array([True, True, True, False]),
    )


def test_range_mode_allows_away_and_dead_end_receivers():
    env = _env()
    loose = PacketEngine(3, routing_mode="range_progress")
    strict = PacketEngine(3)
    physical = {i: env.get_routing_action_mask(i) for i in range(3)}
    assert loose.get_policy_action_masks(env, physical)[0].tolist() == [True, True, True, False]
    assert strict.get_policy_action_masks(env, physical)[0].tolist() == [True, False, False, False]
    # A physically unavailable receiver never becomes valid in the loose mode.
    physical[0][2] = False
    assert not loose.get_policy_action_masks(env, physical)[0][2]


def test_receiver_lock_and_out_of_range_wait_survive_range_mode():
    env = _env()
    engine = PacketEngine(3, routing_mode="range_progress")
    packet = engine.create_packet(0, "COM", 10000., 0.)
    packet["hop_receiver"] = 2
    assert engine.get_policy_action_masks(env)[0].tolist() == [True, False, True, False]
    physical = {i: env.get_routing_action_mask(i) for i in range(3)}
    physical[0][2] = False
    assert engine.get_policy_action_masks(env, physical)[0].tolist() == [True, False, False, False]


@pytest.mark.parametrize("mode,sender,receiver,task,coverage,expected", [
    ("range_progress", 2, 0, "COM", 1., .5),
    ("range_progress", 0, 2, "COM", 1., -.5),
    ("range_progress", 2, 3, "COM", 1., .75),
    ("range_progress", 2, 0, "FOV", .25, .125),
    ("gs_reachable", 2, 0, "COM", 1., 0.),
])
def test_completed_hop_reward_is_signed_payload_weighted_and_sender_local(
    mode, sender, receiver, task, coverage, expected,
):
    engine = PacketEngine(3, routing_mode=mode)
    result = defaultdict(float)
    for key in ["progress_reward_by_sender", "positive_progress_reward_by_sender",
                "negative_progress_reward_by_sender"]:
        result[key] = defaultdict(float)
    result["completed_uav_hops"] = []
    packet = {"id": 0, "task_type": task, "size_bits": 10000.,
              "capture_coverage_ratio": coverage, "hop_service_start_time": 0.}
    event = engine._record_completed_uav_hop_reward(
        _env(), packet, sender, receiver, .3, result, slot_start=.25,
    )
    assert event["progress_reward"] == pytest.approx(expected)
    assert event["cross_slot_transmission"]
    assert result["progress_reward_by_sender"][sender] == pytest.approx(expected)
    assert result["progress_routing_reward"] == pytest.approx(expected)
    assert sum(result["progress_reward_by_sender"].values()) == pytest.approx(expected)


def test_contracts_guard_resolution_and_exact_resume():
    method = MethodSpec.parse("td3_dinkelbach")
    strict = effective_training_config(TrainingConfig(2), method)
    loose = effective_training_config(TrainingConfig(2, routing_mode="range_progress"), method)
    assert loose["routing_reward_progress_beta"] == 1.
    assert loose["mutual_next_hop_guard_default_enabled"] is False
    assert strict["routing_reward_progress_beta"] == 0.
    assert loose["routing_reward_contract_version"] != strict["routing_reward_contract_version"]
    assert "slot_total_all_useful_bits" in strict["routing_reward_formula"]
    assert "slot_total_all_useful_bits" in loose["routing_reward_formula"]
    assert loose["routing_agent_configuration"]["routing_mode"] == "range_progress"
    assert loose["td3_delay_cost_enabled"] == strict["td3_delay_cost_enabled"]
    assert resolve_routing_guard("range_progress") is False
    assert resolve_routing_guard(DEFAULT_ROUTING_MODE) is True
    with pytest.raises(ValueError, match="requires"):
        resolve_routing_guard("range_progress", "on")
    assert saved_routing_mode({}) == DEFAULT_ROUTING_MODE
    legacy = dict(strict)
    legacy.pop("routing_mode")
    _validate_formal_config(legacy, strict, ("routing_mode",))
    with pytest.raises(RuntimeError, match="incompatible"):
        _validate_formal_config(legacy, loose, ("routing_mode",))
    saved = {"training_config": {"routing_mode": "range_progress"}}
    assert restore_resume_routing_mode(saved) == "range_progress"
    with pytest.raises(RuntimeError, match="conflicts"):
        restore_resume_routing_mode(saved, "gs_reachable")
    with pytest.raises(ValueError):
        TrainingConfig(2, routing_mode="typo")


def test_train_resume_evaluate_record_and_restore_mode(tmp_path):
    assert main([
        "td3_dinkelbach", "--episodes", "1", "--episode-seconds", "2",
        "--checkpoint-interval", "1", "--roi-count", "2", "--seed", "20260817",
        "--output-root", str(tmp_path), "--routing-mode", "range_progress",
    ]) == 0
    run_dir = next((tmp_path / "td3_dinkelbach").iterdir())
    resolved = json.loads((run_dir / "resolved_config.json").read_text())
    assert resolved["routing_mode"] == "range_progress"
    assert resolved["mutual_next_hop_guard"] == "off"
    assert resolved["training_config"]["routing_mode"] == "range_progress"
    history = [json.loads(line) for line in (run_dir / "training_history.jsonl").read_text().splitlines()]
    assert history[0]["routing_progress_reward_total"] != 0.
    assert history[0]["routing_reward_total"] == pytest.approx(
        history[0]["routing_delivery_reward_total"] + history[0]["routing_progress_reward_total"]
    )
    model = run_dir / "checkpoints" / "models" / "ep_0001"
    metadata = json.loads((model / "metadata.json").read_text())
    assert metadata["routing_mode"] == "range_progress"
    assert metadata["routing_reward_progress_beta"] == 1.
    with pytest.raises(RuntimeError, match="routing_mode"):
        main(["resume", str(run_dir), "--routing-mode", "gs_reachable"])
    assert main(["resume", str(run_dir), "--target-episodes", "2"]) == 0
    assert main([
        "evaluate", str(run_dir), "--checkpoint-episode", "1", "--smoke",
    ]) == 0
    # The runtime writes the mode into each episode as well as run provenance.
    outputs = list((run_dir / "evaluation").rglob("*.json"))
    assert outputs
    assert any('"routing_mode": "range_progress"' in p.read_text() for p in outputs)
    assert main([
        "evaluate", str(run_dir), "--checkpoint-episode", "1", "--smoke",
        "--routing-mode", "gs_reachable",
    ]) == 0
    assert json.loads((run_dir / "resolved_config.json").read_text())["routing_mode"] == "range_progress"


def test_paper_configuration_and_cache_identity_include_mode():
    from paper_evaluation import _evaluation_config, _evaluation_config_fingerprint
    from scenario_manifest import generate_manifest
    config = _evaluation_config(1, 2, 20260817, routing_mode="range_progress")
    assert config.routing_mode == "range_progress"
    manifest = generate_manifest("test", manifest_seed=20260817, episode_count=1, num_gt=2)
    point = {"point_id": "roi2", "fixed_num_gt": 2}
    a = _evaluation_config_fingerprint("td3_dinkelbach", point, 1, 20260817, manifest)
    b = _evaluation_config_fingerprint("td3_dinkelbach", point, 1, 20260817, manifest,
                                       routing_mode="range_progress")
    assert a != b


def test_cli_accepts_modes_for_train_resume_evaluate():
    parser = build_parser()
    assert parser.parse_args(["td3_dinkelbach", "--routing-mode", "range_progress"]).routing_mode == "range_progress"
    assert parser.parse_args(["resume", "."]).routing_mode is None
    assert parser.parse_args(["evaluate", "."]).routing_mode is None
