"""Run the bounded preselection regression suite through the CPU launcher."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MODULES = (
    "tests.test_episode_rate_global",
    "tests.test_episode_rate_deadline_slot_index",
    "tests.test_episode_rate_bounded_history",
    "tests.test_episode_rate_calibration",
    "tests.test_episode_rate_ddqn_checkpoint",
    "tests.test_episode_rate_integration_config",
    "tests.test_episode_rate_preselection_checkpoint_pilot",
    "tests.test_episode_rate_preselection_runner",
    "tests.test_preselection_physics",
    "tests.test_routing_execution_summary",
    "tests.test_preselection_evaluation_review",
    "tests.test_preselection_critic_inspector",
    "tests.test_training_checkpoints",
    "tests.test_formal_checkpoint_validation",
    "tests.test_movement_mask_checkpoints",
    "tests.test_resume_recovery",
    "tests.test_movement_ablation_contract",
    "tests.test_movement_critic_encoding",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("test evidence must not be overwritten")
    started = time.monotonic()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = dict(status="PASSED" if result.wasSuccessful() else "FAILED",
                  completed_utc=datetime.now(timezone.utc).isoformat(),
                  wall_seconds=time.monotonic() - started,
                  modules=list(MODULES), tests_run=result.testsRun,
                  failures=[dict(test=str(t), traceback=s) for t, s in result.failures],
                  errors=[dict(test=str(t), traceback=s) for t, s in result.errors],
                  skipped=[dict(test=str(t), reason=s) for t, s in result.skipped],
                  transcript=stream.getvalue())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "tests_run", "wall_seconds")}), flush=True)
    if not result.wasSuccessful():
        print(stream.getvalue(), file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
