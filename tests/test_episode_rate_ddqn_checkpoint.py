"""Run with diagnostics/cpu_diagnosis_launcher.py; no original models loaded."""
import copy
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from DDQN import DDQN, routing_action_mask_from_state
from episode_rate_global import append_routing_context, EpisodeRateLedger, ROUTING_RATE_CONTEXT_DIM
from experiment_config import ROUTING_STATE_DIM, ROUTING_ACTION_DIM
from training_checkpoint import (
    _delay_mode, _validate_delay_config_pair, _validate_episode_rate_training_state,
    _routing_replay_fields, _save_replay, _load_replay, _validate_replay_payload,
)
from utils_update_v2 import ReplayBufferEpisodeRateRouting


def agent(**kwargs):
    parameters = dict(state_dim=ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM, action_dim=ROUTING_ACTION_DIM,
                      gamma=1., lambda_cost=.8, eta_c=.02,
                      delay_constraint_mode="episode_rate_global", episode_rate_K_route=100.)
    parameters.update(kwargs)
    return DDQN(**parameters)


def replay(capacity=2, K=100.):
    return ReplayBufferEpisodeRateRouting(ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM, ROUTING_ACTION_DIM,
                                         max_size=capacity, episode_rate_K=K)


def add_row(buffer, slot=0, terminal=False):
    base = np.zeros(ROUTING_STATE_DIM, dtype=np.float32)
    base[0] = 1.
    mask_start = ROUTING_ACTION_DIM - 1 + 8
    base[mask_start + 1] = 1.
    state = append_routing_context(base, 1, 10, 999., remaining_time=.5)
    nxt = append_routing_context(base, 1, 20, 999., remaining_time=0. if terminal else .4995)
    mask = np.zeros(ROUTING_ACTION_DIM, dtype=bool); mask[1] = True
    signed = -.05 - (.05 if terminal else 0.)
    buffer.add(state, 1, nxt, 3., terminal, rate_signed_cost=signed,
               rate_pre_V=1, rate_pre_N=10, rate_post_V=1, rate_post_N=20,
               sender_id=0, slot_index=slot, episode_id=0,
               action_mask=mask, next_action_mask=mask)


class EpisodeRateDDQNTest(unittest.TestCase):
    def test_new_constructor_requires_explicit_compatible_mode_and_gamma(self):
        with self.assertRaises(ValueError): agent(gamma=.99)
        with self.assertRaises(ValueError): agent(state_dim=ROUTING_STATE_DIM)
        with self.assertRaises(ValueError): agent(episode_rate_K_route=None)

    def test_signed_cost_and_non_delay_reward_share_context_and_time(self):
        model, buffer = agent(), replay()
        add_row(buffer)
        captured = []
        for network in (model.q_network, model.cost_network, model.target_q_network, model.target_cost_network):
            for p in network.parameters():
                with torch.no_grad(): p.zero_()
            network.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach().cpu().numpy().copy()))
        with torch.no_grad(): model.target_cost_network.fc_3.bias.fill_(-2.)
        model.train(buffer, batch_size=1)
        summary = model.last_training_summary
        self.assertAlmostEqual(summary["reward_loss"], 9.)
        self.assertAlmostEqual(summary["signed_cost_min"], -5.)
        self.assertAlmostEqual(summary["cost_target_min"], -7.)
        self.assertLess(float(model.cost_network.fc_3.bias[1].detach()), 0.)
        self.assertTrue(captured)
        for values in captured:
            self.assertAlmostEqual(float(values[0, -2]), .8 * 100 / 10000, places=7)
            self.assertIn(round(float(values[0, -1]), 4), (.5, .4995))
        self.assertEqual(model.reward_optimizer_update_count, 1)
        self.assertEqual(model.cost_optimizer_update_count, 1)

    def test_true_terminal_stops_both_q_bootstraps(self):
        model = agent()
        buffer = replay(); add_row(buffer, terminal=True)
        state, action, nxt, reward, cost, not_done, mask, next_mask = buffer.sample_with_masks(1, current_lambda_cost=model.lambda_cost)
        qr, qc, _ = model._safe_targets(nxt, reward, cost, not_done, next_mask)
        self.assertAlmostEqual(float(qr[0]), 3.)
        self.assertAlmostEqual(float(qc[0]), -10.)
        self.assertEqual(routing_action_mask_from_state(nxt, ROUTING_ACTION_DIM).sum().item(), 1)

    def test_constraint_roundtrip_and_cross_mode_rejection(self):
        model = agent(); model.update_cost_multiplier(4, 10)
        state = model.constraint_state(); restored = agent()
        restored.load_constraint_state(state)
        self.assertEqual(state, restored.constraint_state())
        bad = copy.deepcopy(state); del bad["effective_eta"]
        with self.assertRaises(RuntimeError): restored.load_constraint_state(bad)
        legacy = DDQN(ROUTING_STATE_DIM, ROUTING_ACTION_DIM)
        with self.assertRaises(RuntimeError): restored.load_constraint_state(legacy.constraint_state())
        with self.assertRaises(RuntimeError): legacy.load_constraint_state(state)
        self.assertNotIn("delay_constraint_mode", legacy.constraint_state())

    def test_rescaled_K_preserves_effective_dual_dynamics(self):
        first = agent(); second = agent(episode_rate_K_route=500., lambda_cost=.8 / 5, eta_c=.02 / 5)
        for v, n in ((0, 0), (8, 10), (0, 10), (3, 100)):
            first.update_cost_multiplier(v, n); second.update_cost_multiplier(v, n)
            self.assertAlmostEqual(first.lambda_cost * 100., second.lambda_cost * 500.)


class EpisodeRateCheckpointTest(unittest.TestCase):
    def test_actual_factory_model_and_full_checkpoint_roundtrip_after_updates(self):
        from centralized_movement import JOINT_ACTION_DIM, MOVEMENT_STATE_DIM
        from dinkelbach_blocks import DinkelbachBlockState, dinkelbach_config_metadata
        from episode_rate_global import append_movement_context, RateContextScales
        from experiment_config import MethodSpec, effective_training_config
        from HRL_task_aware import formal_training_config
        from movement_agents import create_movement_agent
        from routing_agents import create_routing_agent
        from rng_contract import NamedRNGStreams, CHANNEL_RNG_STREAMS
        from tests.test_training_checkpoints import _lifecycle_training_state, _assert_module_equal
        from training_checkpoint import (save_model_checkpoint, load_model_checkpoint,
                                         save_full_resume_checkpoint, load_full_resume_checkpoint,
                                         FULL_RESUME_LOGGING_SCHEMA_VERSION)
        from utils_update_v2 import ReplayBufferJoint
        cfg = formal_training_config(1, random_seed=77, warmup_joint_transitions=0,
            routing_warmup_transitions=1, delay_constraint_mode="episode_rate_global",
            task_reassignment_trigger_mode="new_roi_periodic", task_reassignment_interval_seconds=20,
            routing_mode="gs_reachable",
            episode_rate_K_move=20., episode_rate_K_route=100.,
            episode_rate_eta_move=.01, episode_rate_eta_route=.02,
            episode_rate_initial_mu=.2, episode_rate_initial_lambda=.8,
            td3_delay_cost_enabled=True)
        method = MethodSpec()
        formal = effective_training_config(cfg, method)
        scales = RateContextScales()

        def components():
            streams = NamedRNGStreams(77)
            for name in CHANNEL_RNG_STREAMS: streams.numpy(name)
            move = create_movement_agent(method, MOVEMENT_STATE_DIM + 4, JOINT_ACTION_DIM, cfg, rng_streams=streams)
            route = create_routing_agent(method, ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM, ROUTING_ACTION_DIM,
                                         rng_streams=streams, training_config=cfg)
            joint = ReplayBufferJoint(MOVEMENT_STATE_DIM + 4, JOINT_ACTION_DIM, max_size=8,
                rng=streams.numpy("movement_replay_sampling"), delay_cost_mode="episode_rate_global",
                episode_rate_K=20., rate_context_scales=scales)
            routing = ReplayBufferEpisodeRateRouting(ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM,
                ROUTING_ACTION_DIM, max_size=8, rng=streams.numpy("safe_ddqn_replay_sampling"),
                episode_rate_K=100., rate_context_scales=scales)
            return move, route, joint, routing, streams

        move, route, joint, routing, streams = components()
        ms = append_movement_context(np.zeros(MOVEMENT_STATE_DIM, dtype=np.float32), 0, 0, 4., 0.)
        movement_mask = np.ones(JOINT_ACTION_DIM // 3, dtype=bool)
        joint.add(ms, np.zeros(JOINT_ACTION_DIM, dtype=np.float32), ms, True, 0., 1., 0., 0., 0.,
                  current_movement_mask=movement_mask, next_movement_mask=movement_mask,
                  rate_signed_cost=0., rate_pre_V=0, rate_pre_N=0, rate_post_V=0, rate_post_N=0)
        base = np.zeros(ROUTING_STATE_DIM, dtype=np.float32); base[0] = 1.
        base[ROUTING_ACTION_DIM - 1 + 8] = 1.
        rs = append_routing_context(base, 0, 0, 80., remaining_time=0.)
        mask = np.zeros(ROUTING_ACTION_DIM, dtype=bool); mask[0] = True
        routing.add(rs, 0, rs, 0., True, rate_signed_cost=0., rate_pre_V=0, rate_pre_N=0,
                    rate_post_V=0, rate_post_N=0, sender_id=0, slot_index=1999,
                    action_mask=mask, next_action_mask=mask, episode_id=0)
        for _ in range(2):
            move.update_joint(joint, current_lambda=0., batch_size=1,
                              td3_delay_cost_enabled=True, mu_delay=.2)
        route.train(routing, batch_size=1); route.update_target()
        self.assertGreater(move.num_actor_update_iteration, 0)
        self.assertGreater(move.num_critic_update_iteration, 0)
        self.assertEqual(route.cost_optimizer_update_count, 1)
        route.update_cost_multiplier(0, 0)
        ledger = EpisodeRateLedger()
        for slot in range(2000): ledger.advance(slot, 0, 0, terminal=slot == 1999)
        dinkelbach = DinkelbachBlockState.from_config(formal)
        event = dinkelbach.record_episode(0., 1.)
        lifecycle = _lifecycle_training_state(1, lambda_after=route.lambda_cost,
            routing_slots=2000, routing_updates=1, routing_warmup=1, movement_post_warmup=500)
        lifecycle["lambda_cost_used_log"] = [.8]
        state = dict(completed_episode_index=0, next_episode_index=1,
            full_resume_logging_schema_version=FULL_RESUME_LOGGING_SCHEMA_VERSION,
            reward_log=[0.], delivered_log=[0.], energy_log=[1.],
            lambda_used_log=[event["dinkelbach_lambda_used"]],
            lambda_after_episode_log=[event["dinkelbach_lambda_after_episode"]],
            total_joint_transitions=500, mu_delay=.2, named_rng_state=streams.state_dict(),
            episode_rate_global_state=dict(ledger=ledger.state_dict(), routing_pending={}, movement_pending=None),
            **lifecycle, **dinkelbach.training_state())
        experiment = dict(method_id=method.method_id, method_spec=method.to_dict(),
            method_spec_fingerprint=method.fingerprint, training_seed=77, git_sha="unit-fixture-only",
            formal_config=formal, **dinkelbach_config_metadata(formal),
            lambda_ee=dinkelbach.current_lambda, dinkelbach_state=dinkelbach.training_state())
        with tempfile.TemporaryDirectory() as directory:
            model_dir, full_dir = Path(directory) / "model", Path(directory) / "full"
            calibration = {"unit_fixture": True}
            save_model_checkpoint(model_dir, episode=0, td3=move, ddqn=route,
                movement_state_dim=MOVEMENT_STATE_DIM + 4, joint_action_dim=JOINT_ACTION_DIM,
                routing_state_dim=ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM,
                calibration=calibration, experiment_metadata=experiment,
                routing_lifecycle_state=lifecycle["routing_lifecycle_state"])
            mm, mr, mj, rr, resumed_streams = components()
            metadata = load_model_checkpoint(model_dir, mm, mr,
                movement_state_dim=MOVEMENT_STATE_DIM + 4, joint_action_dim=JOINT_ACTION_DIM,
                routing_state_dim=ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM,
                expected_formal_config=formal)
            self.assertEqual(metadata["checkpoint_schema_version"], 42)
            self.assertEqual(metadata["routing_control_contract"], "legacy-preselection-held-slot-v1")
            _assert_module_equal(self, move.actor, mm.actor)
            _assert_module_equal(self, route.cost_network, mr.cost_network)
            self.assertEqual(route.constraint_state(), mr.constraint_state())
            save_full_resume_checkpoint(full_dir, episode=0, td3=move, ddqn=route,
                joint_replay=joint, routing_replay=routing, training_state=state,
                formal_config=formal, movement_state_dim=MOVEMENT_STATE_DIM + 4,
                joint_action_dim=JOINT_ACTION_DIM, routing_state_dim=ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM,
                calibration=calibration, experiment_metadata=experiment)
            loaded = load_full_resume_checkpoint(full_dir, td3=mm, ddqn=mr, joint_replay=mj, routing_replay=rr,
                movement_state_dim=MOVEMENT_STATE_DIM + 4, joint_action_dim=JOINT_ACTION_DIM,
                routing_state_dim=ROUTING_STATE_DIM + ROUTING_RATE_CONTEXT_DIM, calibration=calibration,
                expected_formal_config=formal)
            self.assertEqual(loaded["training_state"]["episode_rate_global_state"], state["episode_rate_global_state"])
            self.assertEqual(move.num_actor_update_iteration, mm.num_actor_update_iteration)
            self.assertEqual(route.cost_optimizer_update_count, mr.cost_optimizer_update_count)
            self.assertEqual(len(route.optimizer.state), len(mr.optimizer.state))
            _assert_module_equal(self, move.critic_1, mm.critic_1)
            def assert_tree_equal(left, right):
                if isinstance(left, torch.Tensor):
                    self.assertTrue(torch.equal(left, right))
                elif isinstance(left, dict):
                    self.assertEqual(set(left), set(right))
                    for key in left: assert_tree_equal(left[key], right[key])
                elif isinstance(left, (list, tuple)):
                    self.assertEqual(len(left), len(right))
                    for a, b in zip(left, right): assert_tree_equal(a, b)
                else:
                    self.assertEqual(left, right)
            for source, restored in ((move.actor_optimizer, mm.actor_optimizer),
                    (move.critic_1_optimizer, mm.critic_1_optimizer),
                    (move.critic_2_optimizer, mm.critic_2_optimizer),
                    (route.optimizer, mr.optimizer), (route.cost_optimizer, mr.cost_optimizer)):
                assert_tree_equal(source.state_dict(), restored.state_dict())
            self.assertEqual(mr.loss_log.maxlen, 128)
            self.assertEqual(mr.cost_loss_log.maxlen, 128)
            for field in joint.checkpoint_fields:
                if hasattr(joint, field): np.testing.assert_array_equal(getattr(joint, field)[:joint.size], getattr(mj, field)[:mj.size])
            for field in routing.checkpoint_fields:
                np.testing.assert_array_equal(getattr(routing, field)[:routing.size], getattr(rr, field)[:rr.size])
            resumed_streams.load_state_dict(loaded["training_state"]["named_rng_state"])
            for _ in range(2):
                move.update_joint(joint, current_lambda=0., batch_size=1, td3_delay_cost_enabled=True, mu_delay=.2)
                mm.update_joint(mj, current_lambda=0., batch_size=1, td3_delay_cost_enabled=True, mu_delay=.2)
            route.train(routing, batch_size=1); route.update_target()
            mr.train(rr, batch_size=1); mr.update_target()
            _assert_module_equal(self, move.actor, mm.actor)
            _assert_module_equal(self, move.critic_2, mm.critic_2)
            _assert_module_equal(self, route.cost_network, mr.cost_network)
            self.assertEqual(move.num_actor_update_iteration, mm.num_actor_update_iteration)
            self.assertEqual(route.target_update_count, mr.target_update_count)

    def test_routing_ring_roundtrip_preserves_raw_counters_and_schema(self):
        original = replay()
        for slot in range(3): add_row(original, slot)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routing_replay.npz"
            fields = _routing_replay_fields(original)
            metadata = _save_replay(path, original, fields)
            restored = replay(); _load_replay(path, restored, fields, metadata)
            self.assertEqual((restored.ptr, restored.size, restored.total_added), (1, 2, 3))
            for field in fields: np.testing.assert_array_equal(getattr(restored, field), getattr(original, field))
            with self.assertRaises(RuntimeError):
                _validate_replay_payload(path, replay(K=50.), fields, metadata)
            missing = copy.deepcopy(metadata); del missing["episode_rate_contract"]
            with self.assertRaises(RuntimeError): _validate_replay_payload(path, restored, fields, missing)
            with np.load(path) as saved: arrays = {key: saved[key] for key in saved.files}
            arrays["rate_signed_cost"][0] = 999.
            np.savez_compressed(path, **arrays)
            with self.assertRaises(RuntimeError): _validate_replay_payload(path, restored, fields, metadata)

    def test_old_config_defaults_legacy_and_new_mode_cannot_silently_migrate(self):
        self.assertEqual(_delay_mode({}), "legacy")
        _validate_delay_config_pair({}, {"delay_constraint_mode": "legacy"})
        with self.assertRaises(RuntimeError): _validate_delay_config_pair({}, {"delay_constraint_mode": "episode_rate_global"})

    def test_full_state_requires_real_terminal_drained_slots_and_canonical_counts(self):
        ledger = EpisodeRateLedger()
        for slot in range(2000): ledger.advance(slot, 1 if slot == 0 else 0, 10 if slot == 0 else 0, terminal=slot == 1999)
        state = dict(episode_rate_global_state=dict(ledger=ledger.state_dict(), routing_pending={}, movement_pending=None),
                     packet_engine_state=dict(system_violated_packets=1, system_eligible_packets=10))
        config = dict(delay_constraint_mode="episode_rate_global", episode_seconds=500., routing_slot_seconds=.25)
        _validate_episode_rate_training_state(state, config)
        with self.assertRaises(RuntimeError): _validate_episode_rate_training_state({}, config)
        state["episode_rate_global_state"]["routing_pending"] = {0: "not drained"}
        with self.assertRaises(RuntimeError): _validate_episode_rate_training_state(state, config)


if __name__ == "__main__":
    if torch.cuda._is_compiled():
        raise RuntimeError("run this test through the isolated CPU launcher")
    torch.set_num_threads(1)
    unittest.main()
