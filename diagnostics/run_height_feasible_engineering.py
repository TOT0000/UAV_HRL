"""One real500-second engineering run, checkpoint roundtrip, and bounded audit.

Always execute with cpu_diagnosis_launcher.py. The source A run is read-only.
Engineering starts64/128/128 are not the formal10000-step A experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))
SOURCE = WORKSPACE / 'results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686'
OUTPUT = WORKSPACE / 'results/height_feasible_antisat_engineering/20261210_v1'
VARIANT = 'height_feasible_antisat'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    if isinstance(value, Path):return str(value)
    if isinstance(value, dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):return [plain(v) for v in value]
    return value


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(plain(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def cpu_only():
    import torch
    if torch.cuda._is_compiled() or torch.version.cuda is not None:
        raise RuntimeError('isolated CPU launcher required; refuse GPU runtime')
    torch.set_num_threads(1)
    return torch


def protected_source_check(output):
    inventory=read_json(output/'before_inventory.json')
    rows={path:sha(WORKSPACE/path)==item['sha256'] for path,item in inventory['protected_source_assets'].items()}
    if not all(rows.values()):raise AssertionError('original A source asset changed')
    return dict(count=len(rows),all_unchanged=True,files=rows)


def ensure_source_inventory(output, source):
    """Fresh reproductions protect stable source assets without needing root's inventory."""
    if (output/'before_inventory.json').exists():return
    candidates=[source/'resolved_config.json',source/'scenario_manifest.json']
    for checkpoint in sorted((source/'checkpoints/models').glob('ep_*')):
        assets=[checkpoint/'metadata.json',checkpoint/'models.pt']
        if all(path.is_file() for path in assets):candidates.extend(assets)
    inventory={str(path.relative_to(WORKSPACE)):dict(bytes=path.stat().st_size,sha256=sha(path)) for path in candidates}
    write_json(output/'before_inventory.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        free_disk_bytes=shutil.disk_usage(output).free,protected_source_assets=inventory,
        scope='Immutable source config, manifest and completed model assets only; no original replay copied.'))


def prepare(output, source=SOURCE):
    from HRL_task_aware import TrainingConfig
    from scenario_manifest import ScenarioManifest, generate_manifest
    output.mkdir(parents=True,exist_ok=True)
    if (output/'engineering_plan.json').exists():return read_json(output/'engineering_plan.json')
    if shutil.disk_usage(output).free < 4*2**30:raise RuntimeError('requires at least4GiB free space')
    ensure_source_inventory(output,source)
    resolved=read_json(source/'resolved_config.json');original=resolved['training_config']
    metadata=read_json(source/'checkpoints/models/ep_0200/metadata.json')
    expected=dict(episode_seconds=500,routing_slot_seconds=.25,movement_critic_action_encoding='raw_heading',
        task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,
        routing_mode='gs_reachable',batch_size=64,replay_max_size=50000,policy_delay=2,
        td3_delay_cost_enabled=True,td3_delay_cost_scale_packets=10.,td3_delay_cost_eta=.05)
    for key,value in expected.items():
        if original.get(key)!=value:raise ValueError(f'source A configuration differs: {key}')
    for key in ('movement_critic_start_steps','movement_actor_start_steps','movement_behavior_start_steps'):
        if original.get(key,original['warmup_joint_transitions'])!=10000:raise ValueError('source is not formal A')
    if metadata['movement_agent_kind']!='td3' or metadata['routing_agent_kind']!='safe_ddqn' or metadata['routing_ddqn_gamma']!=.99:
        raise ValueError('source A model family differs')
    if resolved['mutual_next_hop_guard'] not in ('on',True):raise ValueError('source A requires guard on')
    source_manifest=ScenarioManifest.load(source/'scenario_manifest.json')
    manifest=generate_manifest('train',int(resolved['seed']),1)
    if tuple(manifest.episodes)!=tuple(source_manifest.episodes[:1]):raise ValueError('engineering scene differs from original training prefix')
    manifest_path=manifest.save_atomic(output/'engineering_scenario_manifest.json')
    known={f.name for f in fields(TrainingConfig)}
    values={key:value for key,value in original.items() if key in known}
    run=output/'new_run'
    values.update(total_episodes=1,mode='smoke',movement_critic_start_steps=64,
        movement_actor_start_steps=128,movement_behavior_start_steps=128,
        movement_control_variant=VARIANT,movement_antisat_logit_limit=3.,movement_antisat_beta=.001,
        run_directory=str(run),checkpoint_root=str(run/'checkpoints'),resume_dir=None,
        enable_model_checkpoints=True,enable_full_resume=True,model_checkpoint_every=1,full_resume_every=1,
        full_resume_keep_last=2,enable_csv=False,enable_plots=False,
        record_movement_diagnostics=False,routing_cost_audit=False,routing_training_diagnostics=False,
        collect_packet_outcomes=False,packet_outcome_artifact_mode='disabled',packet_outcome_collection_limit=0)
    config=TrainingConfig(**values)
    write_json(output/'engineering_config.json',asdict(config))
    plan=dict(schema='height-feasible-antisat-engineering-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        source_run=str(source),source_config_sha256=sha(source/'resolved_config.json'),
        source_model_sha256=sha(source/'checkpoints/models/ep_0200/models.pt'),
        original_train_manifest=dict(path=str(source/'scenario_manifest.json'),sha256=sha(source/'scenario_manifest.json'),
            content_hash=source_manifest.content_hash,episode_count=source_manifest.episode_count),
        engineering_manifest=dict(path=str(manifest_path),sha256=sha(manifest_path),content_hash=manifest.content_hash),
        engineering_budget=dict(episodes=1,movement_steps=500,routing_slots=2000,critic_start=64,actor_start=128,behavior_start=128),
        formal_starts=dict(critic=10000,actor=10000,behavior=10000),
        unchanged_hyperparameters=dict(batch_size=64,movement_replay_capacity=50000,routing_replay_capacity=200000,
            actor_learning_rate=metadata['movement_agent_configuration']['actor_learning_rate'],
            critic_learning_rate=metadata['movement_agent_configuration']['critic_learning_rate'],
            policy_delay=2,target_noise=.1,target_noise_clip=.25,routing_gamma=.99),
        config_sha256=sha(output/'engineering_config.json'),mutual_next_hop_guard=True,
        source_assets=protected_source_check(output),output_budget_bytes=2*2**30,
        interpretation='Engineering only; lower starts and one episode do not measure formal A training performance.')
    write_json(output/'engineering_plan.json',plan)
    return plan


def module_digest(agent):
    import torch
    h=hashlib.sha256()
    for name,module in sorted(vars(agent).items()):
        if isinstance(module,torch.nn.Module):
            for key,tensor in sorted(module.state_dict().items()):
                h.update((name+':'+key).encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class EngineeringObserver:
    def __init__(self,output):
        self.output=output;self.counts=Counter();self.maxima=Counter();self.witnesses=[];self.trace_hash=hashlib.sha256()
        self.started=time.monotonic();self.first_state=None

    def configure(self,context):
        self.agent=context['movement_agent'];self.router=context['ddqn']
        self.joint=context['joint_replay'];self.routing=context['routing_replay']
        self.initial_movement=module_digest(self.agent);self.initial_routing=module_digest(self.router)

    def transition(self,row):
        raw=np.asarray(row['policy_parameter_action'],dtype=np.float32).reshape(16,3)
        command=np.asarray(row['replay_policy_command_action'],dtype=np.float32).reshape(16,3)
        mask=np.asarray(row['current_movement_mask'],dtype=bool)
        heights=np.asarray(row['policy_heights_m'],dtype=np.float64)
        bounds=np.asarray(row['policy_height_bounds_m'],dtype=np.float64)
        low=np.maximum(-2.,bounds[:,0]-heights);high=np.minimum(2.,bounds[:,1]-heights)
        oracle=raw.copy();oracle[mask,2]=(low[mask]+(raw[mask,2].astype(np.float64)+1.)*.5*(high-low)[mask])/2.
        np.testing.assert_allclose(command,oracle,rtol=0,atol=2e-7)
        np.testing.assert_array_equal(command[:,:2],raw[:,:2])
        np.testing.assert_array_equal(command[~mask],np.tile(np.array([-1.,0.,0.],dtype=np.float32),(int((~mask).sum()),1)))
        np.testing.assert_array_equal(self.joint.action[(self.joint.ptr-1)%self.joint.max_size],command.reshape(-1))
        predicted=heights+2.*command[:,2]
        if mask.any():
            assert np.all(predicted[mask]>=bounds[mask,0]-2e-5) and np.all(predicted[mask]<=bounds[mask,1]+2e-5)
            state_heights=bounds[:,0]+(bounds[:,1]-bounds[:,0])*np.asarray(row['state']).reshape(-1)[np.arange(16)*17+6]
            self.maxima['height_state_reconstruction_error_m']=max(self.maxima['height_state_reconstruction_error_m'],float(np.max(np.abs(state_heights[mask]-heights[mask]))))
        self.counts['movement_intervals']+=1;self.counts[str(row['action_source'])]+=1
        self.counts['active_uav_intervals']+=int(mask.sum());self.counts['inactive_neutral_uav_intervals']+=int((~mask).sum())
        changed=mask & (np.abs(command[:,2]-raw[:,2])>1e-6)
        self.counts['height_mapping_changed_vertical_uav_intervals']+=int(changed.sum())
        double=command.copy();double[mask,2]=(low[mask]+(command[mask,2].astype(np.float64)+1.)*.5*(high-low)[mask])/2.
        self.counts['single_vs_double_mapping_distinguishable_uav_intervals']+=int(np.count_nonzero(mask & (np.abs(double[:,2]-command[:,2])>1e-6)))
        if self.first_state is None:self.first_state=np.asarray(row['state']).copy()
        self.trace_hash.update(np.asarray(row['state'],dtype=np.float32).tobytes());self.trace_hash.update(command.tobytes())
        self.counts['terminal_transitions']+=int(row['done'])
        if len(self.witnesses)<3 and changed.any():
            uid=int(np.flatnonzero(changed)[0]);self.witnesses.append(dict(interval=self.counts['movement_intervals']-1,uid=uid,
                height=float(heights[uid]),bounds=bounds[uid].tolist(),raw=raw[uid].tolist(),command=command[uid].tolist(),
                incorrect_double_mapping_command=double[uid].tolist()))
        if self.counts['movement_intervals']%50==0:
            write_json(self.output/'engineering_progress.json',dict(status='RUNNING',movement_intervals=self.counts['movement_intervals'],
                wall_seconds=time.monotonic()-self.started,critic_updates=int(self.agent.num_critic_update_iteration),
                actor_updates=int(self.agent.num_actor_update_iteration)))


def compact_metrics(row):
    allowed={'movement_control_summary','movement_training_lifecycle','movement_training_timing',
        'movement_reward_decomposition','routing_execution_summary'}
    return {key:value for key,value in row.items() if value is None or isinstance(value,(str,bool,int,float)) or key in allowed}


def run_engineering(output):
    torch=cpu_only()
    from HRL_task_aware import TrainingConfig,train
    from scenario_manifest import ScenarioManifest
    from experiment_config import MethodSpec
    from routing_execution_summary import RoutingExecutionSummary
    plan=read_json(output/'engineering_plan.json')
    if (output/'engineering_result.json').exists():raise FileExistsError('preserve completed engineering evidence')
    config=TrainingConfig(**read_json(output/'engineering_config.json'))
    manifest=ScenarioManifest.load(plan['engineering_manifest']['path'])
    if sha(output/'engineering_config.json')!=plan['config_sha256']:raise ValueError('engineering config changed')
    observer=EngineeringObserver(output);episodes=[];started=time.monotonic()
    result=train(config,scenario_manifest=manifest,method_spec=MethodSpec.parse('td3_dinkelbach'),
        mutual_next_hop_guard=True,checkpoint_episodes=(1,),runtime_observer=observer.configure,
        transition_observer=observer.transition,episode_observer=lambda row:episodes.append(compact_metrics(row)),
        routing_execution_summary=RoutingExecutionSummary(),training_history_manifest_hash=manifest.content_hash)
    assert result['joint_transitions']==500 and result['routing_slots_executed']==2000
    assert result['critic_updates']>0 and result['actor_updates']>0
    assert observer.counts['movement_intervals']==500 and observer.counts['terminal_transitions']==1
    assert module_digest(observer.agent)!=observer.initial_movement
    assert observer.agent.actor_optimizer.state and observer.agent.critic_1_optimizer.state
    full=Path(config.checkpoint_root)/'full/ep_0001';model=Path(config.checkpoint_root)/'models/ep_0001'
    assert (full/'training_state.pt').exists() and (model/'models.pt').exists()
    write_json(output/'engineering_episode_metrics.json',episodes)
    row=dict(status='PASSED',true_horizon_seconds=500,completed_movement_steps=500,routing_slots=2000,
        critic_updates=int(result['critic_updates']),actor_updates=int(result['actor_updates']),
        movement_training_lifecycle=result['movement_training_lifecycle'],
        movement_training_timing=result['movement_training_timing'],
        actual_optimizer_states_nonempty=True,movement_weights_changed=True,
        movement_state_dim=result['movement_state_dim'],routing_state_dim=result['routing_state_dim'],
        movement_control_summary=episodes[0].get('movement_control_summary'),
        routing_execution_summary=episodes[0].get('routing_execution_summary'),
        observer=dict(counts=dict(observer.counts),maxima=dict(observer.maxima),bounded_witnesses=observer.witnesses,
            trace_sha256=observer.trace_hash.hexdigest(),per_step_file_output=False,per_packet_file_output=False),
        full_checkpoint=str(full),model_checkpoint=str(model),wall_seconds=time.monotonic()-started,
        protected_source_assets=protected_source_check(output),engineering_only=True,training_performance_verified=False)
    roundtrip(output,observer,result['calibration'],config,manifest)
    write_json(output/'engineering_result.json',row)
    write_json(output/'engineering_progress.json',dict(status='PASSED',movement_intervals=500,
        critic_updates=row['critic_updates'],actor_updates=row['actor_updates'],
        checkpoint_roundtrip='PASSED',wall_seconds=time.monotonic()-started))
    return row


def roundtrip(output,observer,calibration,config,manifest):
    import torch
    from movement_diagnosis_snapshot import canonical_graph_digest
    from training_checkpoint import load_full_resume_checkpoint,load_model_checkpoint,_joint_replay_fields,_routing_replay_fields
    full=Path(config.checkpoint_root)/'full/ep_0001';model=Path(config.checkpoint_root)/'models/ep_0001'
    agent,router,joint,routing=observer.agent,observer.router,observer.joint,observer.routing
    kwargs=dict(td3=agent,ddqn=router,joint_replay=joint,routing_replay=routing,movement_state_dim=619,
        joint_action_dim=48,routing_state_dim=143,calibration=calibration,
        expected_formal_config=read_json(full/'metadata.json')['experiment']['formal_config'],current_training_manifest=manifest)
    load_full_resume_checkpoint(full,**kwargs)
    def optim_digest():
        return canonical_graph_digest([getattr(agent,name).state_dict() for name in ('actor_optimizer','critic_1_optimizer','critic_2_optimizer')]+
            [getattr(router,name).state_dict() for name in ('optimizer','cost_optimizer')])
    def replay_digest(replay,names):
        counters={name:getattr(replay,name) for name in ('size','ptr','total_added','max_size','n_step','gamma',
            'path_cost_size','path_cost_ptr','path_cost_total_added','n_step_buffer') if hasattr(replay,name)}
        arrays={name:getattr(replay,name)[:getattr(replay,'path_cost_size',replay.size) if name.startswith('path_cost_') else replay.size] for name in names}
        return canonical_graph_digest(dict(counters=counters,fields=arrays,rng=replay.rng.bit_generator.state))
    jfields=_joint_replay_fields(joint);rfields=_routing_replay_fields(routing)
    expected=dict(movement_weights=module_digest(agent),routing_weights=module_digest(router),optimizers=optim_digest(),
        joint_replay=replay_digest(joint,jfields),routing_replay=replay_digest(routing,rfields))
    def random_probe():
        return canonical_graph_digest(dict(python=random.random(),numpy=np.random.random(3),torch=torch.rand(3),
            action=agent.select_action(observer.first_state,add_noise=True,noise_std=.2),
            joint=joint.sample(8,current_lambda=.0001,gamma=1.,include_movement_masks=True,
                td3_delay_cost_enabled=True,mu_delay=.1,delay_cost_scale_packets=10.),routing=routing.sample(8,include_cost=True)))
    expected_random=random_probe()
    for owner in (agent,router):
        for item in vars(owner).values():
            if isinstance(item,torch.nn.Module):
                with torch.no_grad():
                    for parameter in item.parameters():parameter.add_(1.)
            elif isinstance(item,torch.optim.Optimizer):item.state.clear()
    joint.action[:joint.size]=.123;routing.state[:routing.size]=.123
    random.random();np.random.random(17);torch.rand(17)
    restored=load_full_resume_checkpoint(full,**kwargs)
    observed=dict(movement_weights=module_digest(agent),routing_weights=module_digest(router),optimizers=optim_digest(),
        joint_replay=replay_digest(joint,jfields),routing_replay=replay_digest(routing,rfields))
    checks={key:expected[key]==observed[key] for key in expected}
    checks['global_and_named_rng_probe_restored']=expected_random==random_probe()
    checks['next_episode_index_restored']=restored['training_state']['next_episode_index']==1
    assert all(checks.values()),checks
    model_expected=(module_digest(agent),module_digest(router))
    with torch.no_grad():
        for parameter in agent.actor.parameters():parameter.add_(3.)
    load_model_checkpoint(model,agent,router,movement_state_dim=619,joint_action_dim=48,routing_state_dim=143,
        calibration=calibration,expected_formal_config=read_json(model/'metadata.json')['experiment']['formal_config'],
        current_training_manifest=manifest)
    checks['model_weights_roundtrip']=model_expected==(module_digest(agent),module_digest(router))
    assert checks['model_weights_roundtrip']
    write_json(output/'engineering_checkpoint_roundtrip.json',dict(status='PASSED',checks=checks,
        full_checkpoint=str(full),model_checkpoint=str(model),source='actual new500-second engineering run',
        original_A_checkpoint_loaded=False,optimizer_reconstructed=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--source-run',type=Path,default=SOURCE)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cpu_only();output=args.output_dir.resolve()
    prepare(output,args.source_run.resolve())
    if args.prepare_only:print(json.dumps(dict(status='PREPARED',output=str(output))),flush=True);return
    result=run_engineering(output)
    print(json.dumps({key:result[key] for key in ('status','completed_movement_steps','critic_updates','actor_updates','wall_seconds')}),flush=True)


if __name__=='__main__':main()
