"""Full 500 s common-command physics gate; no trained policy or optimizer runs.

This isolated harness exercises the real training replay/slot/cost paths but
replaces only command selection with a recorded deterministic control tape.
Neither version queries its networks.  It is not a learning experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import dataclasses
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, set):
        return sorted(plain(item) for item in value)
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def write_json(path, value):
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8')


def module_hash(agent):
    digest = hashlib.sha256()
    for name, item in sorted(vars(agent).items()):
        if hasattr(item, 'state_dict') and hasattr(item, 'parameters'):
            digest.update(name.encode())
            for key, tensor in sorted(item.state_dict().items()):
                digest.update(key.encode())
                digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def confirm_saved_physical_metrics(output):
    """Independent, read-source-only cross-check of saved raw physical counts.

    Keep the simulation summaries unchanged. This extra check covers all
    saved energy/QoS/VS metrics, in addition to the streaming event hashes.
    """
    paths={mode:output/mode/'summary.json' for mode in ('legacy','episode_rate_global')}
    raw={mode:json.loads(path.read_text(encoding='utf-8')) for mode,path in paths.items()}
    left,right=raw['legacy']['physical_metrics'],raw['episode_rate_global']['physical_metrics']
    if canonical(left) != canonical(right):
        changed=[key for key in sorted(set(left)|set(right)) if left.get(key)!=right.get(key)]
        raise AssertionError(f'physical episode metrics differ: {changed}')
    V,N=int(left['system_qos_violation_count']),int(left['system_qos_eligible_packets'])
    result=dict(status='PASSED',all_saved_physical_metrics_bit_exact=True,
        raw_V=V,raw_N=N,DVP=V/N if N else None,
        complete_useful_mbits=left['total_all_useful_mbits'],
        mobility_energy_j=left['total_mobility_energy_j'],
        complete_ee_mbit_per_j=left['energy_efficiency_mbit_per_j'],
        fov_mean_capture_coverage=left['fov_mean_capture_coverage'],
        source_sha256={mode:hashlib.sha256(path.read_bytes()).hexdigest() for mode,path in paths.items()})
    write_json(output/'physical_metrics_confirmation.json',result)
    return result


class PhysicsAudit:
    """Streaming hashes plus small witnesses, never an all-packet archive."""

    def __init__(self, mode, output, movement, reference=None):
        self.mode, self.output = mode, output
        self.movement, self.reference = movement, reference
        self.slot = -1
        self.movement_index = 0
        self.commands = np.full((2000, 16), -1, dtype=np.int16)
        self.masks = np.zeros((2000, 16, 17), dtype=np.bool_)
        self.state_hashes = np.empty((2000, 16), dtype='S64')
        self.hashes = defaultdict(hashlib.sha256)
        self.counts = Counter()
        self.witnesses = defaultdict(list)
        self.physical_rows = []
        self.models, self.before_models, self.buffers = {}, {}, {}
        self.slot_hops_completed = set()
        self.start_hol = {}
        self.engine = self.env = None
        self.started = time.monotonic()

    def hash(self, stream, value):
        self.hashes[stream].update(canonical(value))
        self.hashes[stream].update(b'\n')

    def witness(self, kind, row):
        # <= 8 examples/category, <= 128 examples total, <= 16 MiB output.
        if len(self.witnesses[kind]) < 8 and sum(map(len, self.witnesses.values())) < 128:
            self.witnesses[kind].append(plain(row))

    def move(self, state, **kwargs):
        i = self.movement_index
        if i >= 500:
            raise AssertionError('extra movement command beyond original horizon')
        self.hash('movement_state_physical', np.asarray(state)[:619])
        self.movement_index += 1
        self.hash('movement_command_raw', self.movement[i])
        return self.movement[i].copy()

    def route(self, state, uav_id, mask, **kwargs):
        uid = int(uav_id)
        mask = np.asarray(mask, dtype=bool)
        if self.reference is None:
            # Frozen non-neural rule: select lowest legal receiver ID.
            # Formal masks already implement physical/lock/guard/WAIT rules.
            forwarding = mask.copy()
            forwarding[uid] = False
            return int(np.flatnonzero(forwarding)[0]) if forwarding.any() else uid
        proposed = int(self.reference.commands[self.slot, uid])
        if proposed < 0 or not mask[proposed]:
            raise AssertionError(f'common command became illegal: slot={self.slot} sender={uid} command={proposed}')
        return proposed

    def routing_override(self, *, uid, slot_index, state, mask,
                         selected_action, selected_prefix):
        uid, slot = int(uid), int(slot_index)
        physical_state = np.asarray(state)[:143]
        state_hash = hashlib.sha256(physical_state.tobytes()).hexdigest().encode()
        self.state_hashes[slot, uid] = state_hash
        self.commands[slot, uid] = int(selected_action)
        self.masks[slot, uid] = mask
        if self.reference is not None:
            np.testing.assert_array_equal(mask, self.reference.masks[slot, uid],
                err_msg=f'formal selection mask changed slot={slot} sender={uid}')
            if state_hash != self.reference.state_hashes[slot, uid]:
                raise AssertionError(f'physical routing observation changed slot={slot} sender={uid}')
            if selected_action != self.reference.commands[slot, uid]:
                raise AssertionError(f'held command changed slot={slot} sender={uid}')
        forwarding = np.asarray(mask).copy()
        forwarding[uid] = False
        if not forwarding.any():
            self.counts['genuine_forced_wait_decisions'] += 1
            self.witness('genuine_forced_wait', dict(slot=slot, sender=uid,
                hol=self.start_hol.get(uid), mask=plain(mask)))
        elif self.start_hol.get(uid) is None:
            self.counts['empty_sender_preselected_forwarding'] += 1
        self.hash('routing_commands_masks_order', dict(slot=slot, sender=uid,
            command=selected_action, mask=mask, selected_prefix=selected_prefix))
        return int(selected_action)

    def hop(self, row):
        self.hash('packet_hop_events', row)
        self.counts['packet_hop_events'] += 1
        phase = row['phase']
        packet, sender = int(row['packet_id']), int(row['sender_uav_id'])
        if phase == 'completed':
            self.slot_hops_completed.add(packet)
            self.counts['completed_uav_hops'] += 1
        if phase != 'started':
            return
        self.counts['started_uav_hops'] += 1
        pkt = self.engine.get_hol_packet(sender)
        detail = dict(row, generation_time=(None if pkt is None else pkt.get('generation_time')),
                      start_hol=self.start_hol.get(sender))
        if self.start_hol.get(sender) is None:
            self.counts['empty_sender_later_serviced_hops'] += 1
            self.witness('empty_sender_later_service', detail)
            if row.get('hop_sequence_number', 1) > 1:
                self.counts['empty_relay_same_slot_forwarding_hops'] += 1
                self.witness('empty_relay_same_slot_forwarding', detail)
        if packet in self.slot_hops_completed:
            self.counts['same_slot_multihop_starts'] += 1
            self.witness('same_slot_multihop', detail)
        if pkt is not None and float(pkt.get('generation_time', -1)) > self.slot * .25 + 1e-12:
            self.counts['later_generated_packet_held_action_hops'] += 1
            self.witness('later_generation_held_action', detail)

    def held(self, row):
        self.hash('held_action_packet_use', row)
        self.counts['held_action_packet_uses'] += 1

    def wrap_slot(self, original, env, engine, *args, **kwargs):
        self.slot = int(round(float(kwargs['current_time']) / .25))
        self.env, self.engine = env, engine
        self.start_hol = {uid: (None if engine.get_hol_packet(uid) is None else
                                int(engine.get_hol_packet(uid)['id'])) for uid in range(16)}
        self.slot_hops_completed = set()
        self.counts['partial_receiver_locked_at_slot_start'] += sum(
            engine.get_hol_packet(uid) is not None and
            engine.get_hol_packet(uid).get('hop_receiver') is not None
            for uid in range(16))
        kwargs['routing_action_override'] = self.routing_override
        result = original(env, engine, *args, **kwargs)
        self.counts['routing_slots'] += 1
        # True non-delay reward, actual active links include link_type (SR/UAV
        # integer sender namespaces overlap), bits and exact active durations.
        row = dict(slot=self.slot, end_time=float(env.current_time),
                   complete_useful_bits=float(result[0]), routing_non_delay_reward=float(result[1]),
                   actual_active_links=result[3],
                   raw_final_bits=float(engine.raw_final_hop_bits),
                   backlog_bits=dict(engine.backlog_bits), s2u_backlog_bits=dict(engine.s2u_backlog_bits))
        self.hash('slot_physics', row)
        self.physical_rows.append(row)
        if self.slot % 4 == 3:
            import HRL_task_aware as hrl
            self.hash('trajectory_task_sr_target_events', hrl._trajectory_state(
                env, actual_time_seconds=env.current_time))
        if self.slot % 200 == 199:
            print(json.dumps(dict(mode=self.mode, stage='fixed_command_physics',
                last_routing_slot=self.slot, last_complete_seconds=env.current_time,
                elapsed_seconds=round(time.monotonic()-self.started, 2))), flush=True)
        return result

    def wrap_serve(self, original, engine, env, actions, *args, **kwargs):
        old_hop = kwargs.get('uav_hop_observer')
        old_held = kwargs.get('held_action_packet_observer')
        def hop(row):
            self.hop(row)
            if old_hop is not None:
                old_hop(row)
        def held(row):
            self.held(row)
            if old_held is not None:
                old_held(row)
        kwargs['uav_hop_observer'], kwargs['held_action_packet_observer'] = hop, held
        return original(engine, env, actions, *args, **kwargs)

    def wrap_progress(self, original, engine, pkt, sender, receiver, bits):
        caller = sys._getframe(1)
        # The caller is the replacement method; its caller is the real event loop.
        event = caller.f_back.f_locals
        start, end = float(event.get('t', -1)), float(event.get('next_time', -1))
        before = float(pkt['rem_bits'])
        lock = pkt.get('hop_receiver')
        result = original(engine, pkt, sender, receiver, bits)
        self.hashes['partial_transmission_progress'].update(struct.pack('<qii5d',
            int(pkt['id']), int(sender), int(receiver), start, end,
            float(bits), before, float(pkt['rem_bits'])))
        self.counts['partial_progress_records'] += 1
        if float(pkt['rem_bits']) > 1e-9:
            self.counts['partial_transmissions'] += 1
            self.witness('partial_and_receiver_lock', dict(slot=self.slot, packet_id=int(pkt['id']),
                sender=int(sender), receiver=int(receiver), pre_lock=lock,
                post_lock=pkt.get('hop_receiver'), start=start, end=end,
                bits=float(bits), remaining=float(pkt['rem_bits'])))
        return result

    def wrap_terminal(self, original, engine, pkt, *args, **kwargs):
        if pkt is not None:
            # Immutable physical identity combines generation/task/source and ID;
            # no cross-branch assertion relies on integer IDs alone.
            self.hash('packet_terminal_events', dict(id=int(pkt['id']),
                task_type=pkt.get('task_type'), source=pkt.get('source'),
                generation_time=pkt.get('generation_time'), deadline_abs=pkt.get('deadline_abs'),
                size_bits=pkt.get('size_bits'), path=pkt.get('path'), hops=pkt.get('hops'),
                finish_time=kwargs.get('current_time', args[0] if args else None),
                reason=kwargs.get('reason'), delivered_useful_bits=pkt.get('delivered_useful_bits')))
            self.counts['packet_terminal_events'] += 1
        return original(engine, pkt, *args, **kwargs)

    def wrap_generation(self, original, engine, env, event):
        pkt = original(engine, env, event)
        self.hash('generation_events', dict(event=event, packet=(None if pkt is None else
            {key:pkt.get(key) for key in ('id','source','task_type','generation_time','deadline_abs','size_bits',
                                        'capture_roi_id','capture_task_id','capture_coverage_ratio','capture_image_quantity')})))
        self.counts['materialized_generation_events'] += 1
        return pkt

    def install(self, stack, hrl):
        from Packet_scheduler_v1 import PacketEngine
        orig_move, orig_router = hrl.create_movement_agent, hrl.create_routing_agent
        def movement_factory(*args, **kwargs):
            agent = orig_move(*args, **kwargs)
            self.models['movement'] = agent
            self.before_models['movement'] = module_hash(agent)
            agent.select_action = self.move
            agent.train = lambda *a, **k: (_ for _ in ()).throw(AssertionError('optimizer must remain disabled'))
            return agent
        def routing_factory(*args, **kwargs):
            agent = orig_router(*args, **kwargs)
            self.models['routing'] = agent
            self.before_models['routing'] = module_hash(agent)
            agent.select_action = self.route
            agent.train = lambda *a, **k: (_ for _ in ()).throw(AssertionError('optimizer must remain disabled'))
            # Freeze the dual value while preserving production episode bookkeeping.
            agent.eta_c = 0.
            return agent
        stack.enter_context(mock.patch.object(hrl, 'create_movement_agent', movement_factory))
        stack.enter_context(mock.patch.object(hrl, 'create_routing_agent', routing_factory))
        slot_original = hrl._run_routing_slot
        stack.enter_context(mock.patch.object(hrl, '_run_routing_slot',
            lambda env, engine, *a, **k: self.wrap_slot(slot_original, env, engine, *a, **k)))
        for name, wrapper in [('serve_event_driven_slot', self.wrap_serve),
                              ('record_hop_transmission', self.wrap_progress),
                              ('mark_packet_done', self.wrap_terminal),
                              ('materialize_generation_event', self.wrap_generation)]:
            original = getattr(PacketEngine, name)
            def replacement(engine, *args, _original=original, _wrapper=wrapper, **kwargs):
                return _wrapper(_original, engine, *args, **kwargs)
            stack.enter_context(mock.patch.object(PacketEngine, name, replacement))
        for name in ('ReplayBufferJoint', 'ReplayBufferDiscrete', 'ReplayBufferEpisodeRateRouting'):
            original = getattr(hrl.utils_update_v2, name)
            def buffer_factory(*args, _name=name, _original=original, **kwargs):
                obj = _original(*args, **kwargs)
                self.buffers[_name] = obj
                return obj
            stack.enter_context(mock.patch.object(hrl.utils_update_v2, name, buffer_factory))

    def finish(self, result):
        if self.slot != 1999 or self.movement_index != 500 or self.env.current_time != 500.:
            raise AssertionError('must run from zero through original true 500 s endpoint')
        for key in ('critic_updates', 'actor_updates', 'ddqn_training_updates',
                    'routing_reward_optimizer_update_count', 'routing_cost_optimizer_update_count'):
            if result[key] != 0:
                raise AssertionError(f'physics-only run unexpectedly learned: {key}')
        after_models = {name: module_hash(agent) for name, agent in self.models.items()}
        if after_models != self.before_models:
            raise AssertionError('model weights changed during fixed-command comparison')
        self.hash('final_channel_state', result['channel_lifecycle_state'])
        metrics = result['episode_metrics'][0]
        metric_names = [key for key in metrics if any(word in key for word in
            ('delivered', 'useful', 'energy', 'eligible', 'violat', 'quality', 'coverage'))]
        physical_metrics = {key: metrics[key] for key in metric_names if key not in
            {'routing_immediate_cost_sum', 'routing_terminal_cost_sum', 'routing_replay_cost_sum'}}
        # Only explicitly physical final metrics are compared, since cost/replay
        # learning counters intentionally have different semantics.
        physical_keys = ('total_mobility_energy_j', 'total_all_useful_mbits', 'total_timely_useful_mbits',
                         'total_late_useful_mbits', 'energy_efficiency_mbit_per_j',
                         'total_deadline_violations', 'fov_mean_capture_coverage')
        V,N = self.engine.system_qos_counts()
        physical_final = {key:metrics[key] for key in physical_keys}
        physical_final.update(system_V=V,system_N=N,system_DVP=V/N if N else None)
        self.hash('physical_episode_metrics', physical_final)
        replay_checks = dict(joint_replay_size=result['joint_replay_size'],
                             routing_replay_size=result['routing_replay_size'])
        if self.mode == 'episode_rate_global':
            route = self.buffers['ReplayBufferEpisodeRateRouting']
            if route.size != 32000:
                raise AssertionError(f'global slot replay must contain 16*2000 rows, got {route.size}')
            for slot in range(2000):
                rows = np.flatnonzero(route.slot_index[:route.size] == slot)
                if len(rows) != 16 or len(np.unique(route.sender_id[rows])) != 16:
                    raise AssertionError('global slot replay did not preserve all sender actions')
                if not np.all(route.rate_signed_cost[rows] == route.rate_signed_cost[rows[0]]):
                    raise AssertionError('slot global cost differs across sender rows')
            representative = np.arange(0,32000,16)
            cost_sum = float(np.sum(route.rate_signed_cost[representative], dtype=np.float64))
            ledger = metrics['episode_rate_global']['ledger']
            if not np.isclose(cost_sum, ledger['signed_cost_sum'], atol=1e-7, rtol=0):
                raise AssertionError('slot replay global cost is not conserved once per slot')
            replay_checks.update(slot_count=2000, sender_rows_per_slot=16,
                once_per_slot_signed_cost_sum=cost_sum, ledger=ledger,
                terminal_sender_rows=int(np.count_nonzero(route.not_done[:route.size] == 0)))
        summary = dict(status='COMPLETED', mode=self.mode, from_seconds=0., true_terminal_seconds=500.,
            all_controls_common_fixed_tape=True, exploration_applied=False, learning_disabled=True,
            model_weights_unchanged=True, model_hashes=after_models,
            movement_state_dim=result['movement_state_dim'], routing_state_dim=result['routing_state_dim'],
            counts=dict(self.counts), hashes={key:value.hexdigest() for key,value in self.hashes.items()},
            physical_metrics=physical_metrics, canonical_physical_metrics=physical_final,
            replay_checks=replay_checks, episode_rate_global=metrics.get('episode_rate_global'),
            optimizer_updates={key:result[key] for key in ('critic_updates','actor_updates','ddqn_training_updates')},
            elapsed_seconds=time.monotonic()-self.started)
        self.output.mkdir(parents=True,exist_ok=True)
        write_json(self.output/'summary.json', summary)
        write_json(self.output/'bounded_witnesses.json', dict(self.witnesses))
        with (self.output/'slot_physics.jsonl').open('w',encoding='utf-8') as handle:
            for row in self.physical_rows:
                handle.write(canonical(row).decode()+'\n')
        np.savez_compressed(self.output/'control_tape.npz', movement=self.movement,
                            routing_commands=self.commands, routing_masks=self.masks,
                            routing_physical_state_sha256=self.state_hashes)
        return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=2026120916)
    parser.add_argument('--verify-existing',action='store_true',
                        help='confirm saved raw physical counts without running or changing simulation summaries')
    args=parser.parse_args()
    if args.verify_existing:
        confirmation=confirm_saved_physical_metrics(args.output_dir.resolve())
        print(json.dumps(confirmation,ensure_ascii=False),flush=True)
        return
    import torch
    if torch.__version__ != '2.13.0+cpu' or torch.cuda._is_compiled():
        raise RuntimeError('use the verified isolated CPU launcher')
    torch.set_num_threads(1)
    import HRL_task_aware as hrl
    from experiment_config import MethodSpec
    from scenario_manifest import generate_manifest
    output=args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('full comparison requires a new output directory')
    output.mkdir(parents=True)
    manifest=generate_manifest('train', args.seed, 1, num_gt=4)
    manifest.save(output/'scenario_manifest.json')
    # Independent predeclared movement tape, no data-dependent selection.
    movement=np.random.default_rng(args.seed+731).uniform(-1.,1.,(500,48)).astype(np.float32)
    config_common=dict(mode='custom',episode_seconds=500,random_seed=args.seed,
        movement_critic_action_encoding='sin_cos',movement_critic_start_steps=10**9,
        movement_actor_start_steps=10**9,movement_behavior_start_steps=0,
        warmup_joint_transitions=0,routing_warmup_transitions=10**9,replay_max_size=501,
        td3_delay_cost_enabled=True,td3_delay_cost_initial_mu=.1,td3_delay_cost_eta=0.,
        task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,
        routing_mode='gs_reachable',enable_model_checkpoints=False,enable_full_resume=False,
        enable_plots=False,enable_csv=False)
    reference=None
    summaries={}
    for mode in ('legacy','episode_rate_global'):
        overrides=dict(config_common,delay_constraint_mode=mode)
        if mode=='episode_rate_global':
            overrides.update(episode_rate_K_move=309.37682987481605,episode_rate_K_route=1.,
                episode_rate_eta_move=0.,episode_rate_eta_route=0.,
                episode_rate_initial_mu=.1,episode_rate_initial_lambda=1.)
            if 'episode_rate_scale_source' in hrl.TrainingConfig.__dataclass_fields__:
                overrides['episode_rate_scale_source']='physical_equivalence_fixed_commands'
        config=hrl.formal_training_config(1,**overrides)
        write_json(output/f'{mode}_config.json',dataclasses.asdict(config))
        audit=PhysicsAudit(mode,output/mode,movement,reference)
        with ExitStack() as stack:
            audit.install(stack,hrl)
            result=hrl.train(config,scenario_manifest=manifest,
                method_spec=MethodSpec.parse('td3_dinkelbach'),mutual_next_hop_guard=True)
            summaries[mode]=audit.finish(result)
        if reference is None:
            reference=audit
    left,right=summaries['legacy'],summaries['episode_rate_global']
    if set(left['hashes']) != set(right['hashes']):
        raise AssertionError('comparison streams differ')
    failures={key:dict(legacy=left['hashes'][key],episode_rate_global=right['hashes'][key])
              for key in left['hashes'] if left['hashes'][key] != right['hashes'][key]}
    required=('empty_relay_same_slot_forwarding_hops','later_generated_packet_held_action_hops',
              'same_slot_multihop_starts','partial_transmissions',
              'partial_receiver_locked_at_slot_start','genuine_forced_wait_decisions')
    missing=[key for key in required if not left['counts'].get(key)]
    comparison=dict(status='PASSED' if not failures and not missing else 'FAILED',
        physical_equivalence_passed=not bool(failures or missing), true_horizon_seconds=500.,
        seed=args.seed,scenario_manifest_hash=manifest.content_hash,
        from_seconds=0.,true_terminal_seconds=500.,mismatched_hash_streams=failures,
        missing_required_witnesses=missing,physical_streams_exactly_equal=not bool(failures),
        required_behavior_counts={key:left['counts'].get(key,0) for key in required},
        modes=summaries,
        control_contract='predeclared 500 raw movement commands; legacy frozen lowest-legal-ID router records all 32000 proposals and formal masks; global mode replays exactly; no neural Q or actor query; original physical/mask/guard/projection/event rules',
        costs='engineering Kroute=1 only; not sensitivity calibration or pilot scale',
        scope='fixed-command physical consistency, not policy performance or learning improvement',
        tolerance='bit-exact ordered event/state/slot streams; no widened numeric tolerance')
    write_json(output/'comparison.json',comparison)
    confirm_saved_physical_metrics(output)
    print(json.dumps(dict(status=comparison['status'],mismatches=list(failures),missing=missing,
        required_behavior_counts=comparison['required_behavior_counts']),ensure_ascii=False),flush=True)
    if failures or missing:
        raise AssertionError('physics gate failed; see comparison.json')


if __name__=='__main__':
    main()
