"""Offline aggregate accounting for checkpoints created before live auditing.

This cannot reconstruct first-violation queue positions or optimizer draws.
Those fields are explicitly unknown; replay retention is not sampling proof.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def audit_legacy_checkpoint(checkpoint_directory):
    directory = Path(checkpoint_directory)
    saved = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=False)
    state = saved["training_state"]
    packet = state["packet_engine_state"]
    diagnostic = state["routing_transition_state"]["episode_diagnostics"]
    system_violations = int(packet["system_violated_packets"])
    routing_violations = int(packet["routing_stage_violated_packets"])
    cost_amount = float(diagnostic["packet_path_terminal_cost_sum"])
    unit_contract = saved["training_state"]["routing_transition_state"]["schema_version"] == "guarded-decision-mask-and-packet-path-cost-v6"
    known_unattributed = routing_violations - int(cost_amount) if unit_contract and cost_amount.is_integer() else None
    complete_count = sum(int(v) for v in packet.get("delivery_path_packet_counts", {}).values())
    report = {
        "schema_version": "routing-cost-legacy-checkpoint-accounting-v1",
        "checkpoint_directory": str(directory.resolve()),
        "episode": int(state["completed_episode_index"]) + 1,
        "observability": "aggregate counters and retained replay only; no historical first-violation or optimizer-sampling trace",
        "system_eligible_packet_count": int(packet["system_eligible_packets"]),
        "system_violated_packet_count": system_violations,
        "routing_stage_violated_packet_count": routing_violations,
        "pre_routing_violated_packet_count": system_violations - routing_violations,
        "terminal_cost_amount": cost_amount,
        "unit_terminal_cost_contract_verified": unit_contract,
        "routing_violation_without_cost_terminal_count": known_unattributed,
        "routing_violation_without_cost_terminal_fraction": None if known_unattributed is None or not routing_violations else known_unattributed / routing_violations,
        "terminal_without_decision_count": int(diagnostic["pre_routing_terminal_without_decision_count"]),
        "complete_packet_count": complete_count,
        "unfinished_packet_count": int(packet["system_eligible_packets"]) - complete_count,
        "delivery_path_packet_counts": packet.get("delivery_path_packet_counts", {}),
        "delivery_path_useful_bits": packet.get("delivery_path_useful_bits", {}),
        "first_violation_stage": "unknown",
        "first_violation_queue_position": "unknown",
        "upstream_already_expired": "unknown",
        "effective_service_choice": "unknown",
        "physical_vs_hol_lock": "unknown",
        "actual_cost_sample_coverage": "unknown",
        "actual_optimizer_sample_coverage": "unknown",
        "duplicate_attribution": "unknown",
    }
    replay_path = directory / "routing_replay.npz"
    if replay_path.exists():
        with np.load(replay_path, allow_pickle=False) as replay:
            values = replay["path_cost_value"].reshape(-1)
            report["retained_replay"] = {
                "row_count": int(values.size),
                "positive_cost_row_count": int(np.count_nonzero(values > 0)),
                "cost_amount": float(np.sum(values, dtype=np.float64)),
                "distinct_packet_ids": int(np.unique(replay["path_cost_packet_id"]).size),
                "is_actual_optimizer_coverage": False,
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_legacy_checkpoint(args.checkpoint_directory)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
