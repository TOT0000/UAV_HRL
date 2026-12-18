"""Runtime snapshot tests without training or a long simulation."""

from collections import deque
from pathlib import Path
import tempfile
import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from movement_diagnosis_snapshot import EvaluationSnapshot, canonical_graph_digest
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from Packet_scheduler_v1 import PacketEngine
from rng_contract import NamedRNGStreams
from Simulator import Simulator
from routing_transition_ledger import RoutingTransitionLedger
from utils_update_v2 import ReplayBufferDiscrete


def _context():
    streams = NamedRNGStreams(123)
    channel_rng = streams.numpy("evaluation_channel_small_scale_fading")
    env = SimpleNamespace(current_time=50.0, rng_streams=streams, channel_rng=channel_rng)
    manager = SimpleNamespace(env=env, visited=np.array([[True, False]]), commands={1: (1., 0., 0.)})
    env.search_path_manager = manager
    packet = {"id": 11, "deadline_abs": 50.01, "rem_bits": 93.0, "hop_bits_sent": 7.0, "hop_receiver": 1}
    engine = SimpleNamespace(packet_pool=[packet], uav_queues={0: deque([packet])}, generation_clocks={"FOV:0": 50.2}, deadline_heap=[(50.01, 11)])
    return {"env": env, "packet_engine": engine, "rng_streams": streams, "interval": 50,
            "episode_delivered_mbits": 10.5, "episode_energy": 300.0, "episode_reward": -2.0}


class MovementDiagnosisSnapshotTest(unittest.TestCase):
    def test_capture_and_forks_preserve_aliases_partial_hops_and_original(self):
        original = _context()
        before = canonical_graph_digest(original)
        snapshot = EvaluationSnapshot.capture(original, source={"scenario_id": "fixed:1", "time_seconds": 50})
        original["packet_engine"].packet_pool[0]["rem_bits"] = 1.0
        a, b = snapshot.fork(), snapshot.fork()
        self.assertIs(a["env"].search_path_manager.env, a["env"])
        self.assertIs(a["env"].rng_streams, a["rng_streams"])
        self.assertIs(a["env"].channel_rng, a["rng_streams"].numpy("evaluation_channel_small_scale_fading"))
        packet = a["packet_engine"].packet_pool[0]
        self.assertIs(packet, a["packet_engine"].uav_queues[0][0])
        self.assertEqual((packet["rem_bits"], packet["hop_bits_sent"], packet["hop_receiver"]), (93.0, 7.0, 1))
        self.assertEqual(canonical_graph_digest(a), before)
        packet["rem_bits"] = 2.0
        self.assertEqual(b["packet_engine"].packet_pool[0]["rem_bits"], 93.0)
        self.assertEqual(snapshot.fork()["packet_engine"].packet_pool[0]["rem_bits"], 93.0)

    def test_fork_rngs_replay_without_consuming_original_numpy_or_torch(self):
        context = _context()
        original_streams = context["rng_streams"]
        original_streams.torch("td3_target_policy_noise", "cpu")
        before = canonical_graph_digest(context)
        snapshot = EvaluationSnapshot.capture(context, source={})
        a, b = snapshot.fork(), snapshot.fork()
        np.testing.assert_array_equal(a["env"].channel_rng.normal(size=10), b["env"].channel_rng.normal(size=10))
        ga = a["rng_streams"].torch("td3_target_policy_noise", "cpu")
        gb = b["rng_streams"].torch("td3_target_policy_noise", "cpu")
        self.assertTrue(torch.equal(torch.rand(10, generator=ga), torch.rand(10, generator=gb)))
        self.assertEqual(canonical_graph_digest(context), before)

    def test_digest_is_order_independent_but_sensitive_to_aliases_and_counters(self):
        shared = {"cost": 3.0}
        left = {"b": {3, 1, 2}, "a": [shared, shared], "steps": 10}
        right = {"steps": 10, "a": [shared, shared], "b": {2, 1, 3}}
        self.assertEqual(canonical_graph_digest(left), canonical_graph_digest(right))
        self.assertNotEqual(canonical_graph_digest(left), canonical_graph_digest({**right, "a": [{"cost": 3.0}, {"cost": 3.0}]}))
        self.assertNotEqual(canonical_graph_digest(left), canonical_graph_digest({**right, "steps": 11}))

    def test_atomic_save_load_preserves_digest_and_no_temporary_remains(self):
        snapshot = EvaluationSnapshot.capture(_context(), source={"episode": 2, "sampling_rule": "fixed_time"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.snapshot"
            snapshot.save(path)
            loaded = EvaluationSnapshot.load(path)
            self.assertEqual(snapshot.digest(), loaded.digest())
            self.assertEqual(list(Path(directory).iterdir()), [path])
            self.assertIs(loaded.fork()["env"].search_path_manager.env.rng_streams.__class__, NamedRNGStreams)

    def test_compressed_roundtrip_keeps_all_state_and_raw_load_stays_compatible(self):
        context = _context()
        context["compressible_array"] = np.zeros(32768, dtype=np.int32)
        snapshot = EvaluationSnapshot.capture(context, source={"episode": 2})
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "legacy.pkl"
            compressed = Path(directory) / "snapshot.pkl.gz"
            snapshot.save(raw)
            self.assertEqual(snapshot.save(compressed, compress=True), str(compressed))
            self.assertTrue(compressed.read_bytes().startswith(b"\x1f\x8b"))
            self.assertLess(compressed.stat().st_size, raw.stat().st_size)
            for path in (raw, compressed):
                loaded = EvaluationSnapshot.load(path)
                self.assertEqual(snapshot.digest(), loaded.digest())
                forked = loaded.fork()
                self.assertIs(forked["env"].search_path_manager.env, forked["env"])
                self.assertIs(forked["packet_engine"].packet_pool[0], forked["packet_engine"].uav_queues[0][0])
                np.testing.assert_array_equal(forked["compressible_array"], context["compressible_array"])
            # Loading is format-driven, not dependent on a filename suffix.
            renamed = Path(directory) / "compressed-without-gz.pkl"
            compressed.rename(renamed)
            self.assertEqual(EvaluationSnapshot.load(renamed).digest(), snapshot.digest())
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    def test_models_replay_callbacks_and_missing_roots_are_rejected(self):
        for forbidden in (torch.nn.Linear(2, 2), ReplayBufferDiscrete(2, 2, max_size=2), lambda: None):
            context = _context()
            context["nested"] = {"forbidden": forbidden}
            with self.assertRaises(TypeError):
                EvaluationSnapshot.capture(context, source={})
        with self.assertRaisesRegex(ValueError, "missing runtime roots"):
            EvaluationSnapshot.capture({}, source={})

    def test_real_domain_graph_clones_packet_pool_rng_and_search_without_reset(self):
        streams = NamedRNGStreams(9)
        env = Simulator(num_UAV=16, rng_streams=streams, evaluation=True)
        env.num_GT = 2
        env.reset_environment()
        engine = PacketEngine(16)
        packet = engine.create_packet(0, "FOV", 100.0, 0.0)
        packet["hop_receiver"] = 1
        packet["rem_bits"] = 95.0
        packet["hop_bits_sent"] = 5.0
        snapshot = EvaluationSnapshot.capture({"env": env, "packet_engine": engine, "rng_streams": streams, "interval": 0}, source={"kind": "unit_fixture_no_training"})
        forked = snapshot.fork()
        self.assertIs(forked["env"].search_path_manager.env, forked["env"])
        self.assertIs(forked["packet_engine"].packet_pool[0], forked["packet_engine"].uav_queues[0][0])
        self.assertEqual(forked["packet_engine"].packet_pool[0]["rem_bits"], 95.0)
        self.assertEqual(canonical_graph_digest(forked), canonical_graph_digest(snapshot.fork()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "real.snapshot"
            snapshot.save(path)
            loaded = EvaluationSnapshot.load(path)
            self.assertEqual(loaded.digest(), snapshot.digest())
            restored = loaded.fork()
            self.assertIs(restored["packet_engine"].packet_pool[0], restored["packet_engine"].uav_queues[0][0])

    def test_root_runtime_keys_none_prefix_global_rng_and_live_ledger_serialize(self):
        context = dict.fromkeys(DIAGNOSTIC_RUNTIME_KEYS)
        context.update(_context())
        context.update(_python_rng_state=random.getstate(), _numpy_rng_state=np.random.get_state(), _torch_rng_state=torch.get_rng_state())
        ledger = RoutingTransitionLedger()
        ledger.create(agent_id=0, state=np.zeros(4), action=1, action_mask=np.ones(3, dtype=bool), tag_gt=2, packet_id=11)
        context["routing_transition_ledger"] = ledger
        context["expected_next_movement_state"] = None
        before = canonical_graph_digest(context)
        snapshot = EvaluationSnapshot.capture(context, source={"actual_time_seconds": 50, "episode": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full-context.snapshot"
            snapshot.save(path)
            restored = EvaluationSnapshot.load(path).fork()
        self.assertEqual(canonical_graph_digest(restored), before)
        self.assertEqual(canonical_graph_digest(context), before)
        self.assertIsNone(restored["expected_next_movement_state"])
        self.assertEqual(restored["routing_transition_ledger"].packet_pending[11]["transition_id"], 0)


if __name__ == "__main__":
    unittest.main()
