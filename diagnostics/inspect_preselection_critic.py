"""Read-only, bounded in-replay TD3 Bellman diagnostics; use CPU launcher.

This does not estimate true Q, run an environment, rank counterfactual actions,
train a model, or restore the checkpoint's RNG into the running process.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
MAX_SAMPLES=256
DEFAULT_SAMPLE_SEED=2026120929
DEFAULT_NOISE_SEED=2026120929
NETWORK_NAMES=('actor','actor_target','critic_1','critic_1_target','critic_2','critic_2_target')


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def tensor_hash(networks):
    digest=hashlib.sha256()
    for name,network in sorted(networks.items()):
        digest.update(name.encode())
        for key,tensor in sorted(network.state_dict().items()):
            digest.update(key.encode());digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def distribution(value):
    array=np.asarray(value,dtype=np.float64).reshape(-1)
    if not len(array) or not np.isfinite(array).all():raise ValueError('empty or nonfinite diagnostic values')
    return dict(n=int(len(array)),mean=float(array.mean()),std=float(array.std()),
        min=float(array.min()),p05=float(np.quantile(array,.05)),p25=float(np.quantile(array,.25)),
        median=float(np.median(array)),p75=float(np.quantile(array,.75)),p95=float(np.quantile(array,.95)),max=float(array.max()))


def checkpoint_parameters(payload,metadata):
    """Use the production nested dual state; never infer mu from a flat hint."""
    from HRL_task_aware import TD3DelayCostState
    formal=metadata['experiment']['formal_config']
    state=payload['training_state']
    if not isinstance(state.get('td3_delay_cost_state'),dict):
        raise ValueError('full checkpoint lacks canonical training_state.td3_delay_cost_state')
    dual=TD3DelayCostState.from_training_state(state,SimpleNamespace(**formal),require_state=True)
    canonical=state['td3_delay_cost_state']
    metadata_dual=metadata['experiment'].get('td3_delay_cost_state')
    if not isinstance(metadata_dual,dict) or metadata_dual!=canonical:
        raise ValueError('full checkpoint TD3 delay metadata disagrees with canonical training state')
    current_lambda=float(metadata['experiment']['lambda_ee'])
    if 'current_dinkelbach_lambda' not in state:
        raise ValueError('full checkpoint lacks canonical current_dinkelbach_lambda')
    if current_lambda!=float(state['current_dinkelbach_lambda']):
        raise ValueError('full checkpoint current Dinkelbach lambda differs from metadata')
    return dict(lambda_ee=current_lambda,movement_mu_delay=float(dual.current_mu_delay),
        mu_source='training_state.td3_delay_cost_state.current_mu_delay',
        lambda_source='training_state.current_dinkelbach_lambda',
        metadata_mu_corroborated=True,payload_lambda_corroborated=True)


def parameter_preflight(full_checkpoint,output):
    """Check real canonical parameter fields without reading replay or Q."""
    import torch
    if torch.cuda._is_compiled():raise RuntimeError('use the isolated CPU launcher')
    from training_checkpoint import _validate_checkpoint_schema
    full=Path(full_checkpoint).resolve();out=Path(output).resolve()
    if out.exists() or out.is_relative_to(full):raise ValueError('parameter evidence requires a new independent output directory')
    files=[full/'metadata.json',full/'training_state.pt']
    before={str(path):sha(path) for path in files}
    metadata=read(files[0]);_validate_checkpoint_schema(metadata)
    payload=torch.load(files[1],map_location='cpu',weights_only=False)
    parameters=checkpoint_parameters(payload,metadata)
    after={str(path):sha(path) for path in files}
    if before!=after:raise AssertionError('parameter preflight changed original checkpoint files')
    result=dict(status='PARAMETERS_VERIFIED',checkpoint_episode=int(metadata['episode'])+1,
        full_checkpoint=str(full),parameters=parameters,input_sha256_before=before,input_sha256_after=after,
        checkpoint_files_unchanged=True,replay_arrays_read=0,neural_queries=0,gradient_updates=0,environment_rollouts=0,
        canonical_dual_state=payload['training_state']['td3_delay_cost_state'])
    out.mkdir(parents=True)
    (out/'parameter_preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],episode=result['checkpoint_episode'],parameters=parameters)),flush=True)
    return result


def sampled_replay(path, replay_metadata, formal, samples, sample_seed):
    """Decompress at most one source field at once; allocate <=256 replay rows."""
    from utils_update_v2 import ReplayBufferJoint
    from episode_rate_global import RateContextScales
    if type(samples) is not int or not 1<=samples<=MAX_SAMPLES:raise ValueError('sample budget is 1..256')
    size=int(replay_metadata['size'])
    if size<=0:raise ValueError('checkpoint movement replay is empty')
    indices=np.random.default_rng(sample_seed).choice(size,size=min(samples,size),replace=False)
    mode=formal.get('delay_constraint_mode','legacy')
    K=formal.get('episode_rate_K_move') if mode=='episode_rate_global' else None
    scales=(RateContextScales(formal['episode_rate_count_scale'],formal['episode_rate_coefficient_scale'],formal['episode_rate_lambda_scale'])
            if mode=='episode_rate_global' else None)
    with np.load(path,allow_pickle=False) as source:
        state=source['state']
        if state.shape[0]!=size:raise ValueError('checkpoint movement replay size disagrees with metadata')
        state_dim=state.shape[1];del state
        action_dim=source['action'].shape[1]
        replay=ReplayBufferJoint(state_dim,action_dim,max_size=len(indices),
            rng=np.random.default_rng(sample_seed),delay_cost_mode=mode,
            episode_rate_K=K,rate_context_scales=scales)
        for field in replay.checkpoint_fields:
            if field not in source:raise ValueError('checkpoint replay lacks '+field)
            raw=source[field]
            if raw.shape[0]!=size:raise ValueError('checkpoint replay field row count differs: '+field)
            getattr(replay,field)[:]=raw[indices];del raw
    replay.size=len(indices);replay.total_added=len(indices)
    if not replay.movement_mask_valid.all():raise ValueError('sample lacks authoritative movement masks')
    return replay,indices


def reward_batch(replay,formal,method,current_lambda,current_mu):
    from episode_rate_global import rewrite_movement_context
    from experiment_config import MOVEMENT_CONSTRAINT_WEIGHT_C9, MOVEMENT_CONSTRAINT_WEIGHT_C10, MOVEMENT_CONSTRAINT_WEIGHT_COM
    if method.get('method_id')!='td3_dinkelbach' or method.get('reward_mode')!='dinkelbach':
        raise ValueError('this bounded pilot inspector supports the unchanged TD3 Dinkelbach reward only')
    if any(method.get(name,False) for name in ('llm_enabled','potential_enabled','rnd_enabled')):
        raise ValueError('additional learned/shaping/intrinsic rewards are unsupported in this pilot inspector')
    indices=np.arange(replay.size)
    enabled=bool(formal.get('td3_delay_cost_enabled',False))
    options=dict(current_lambda=current_lambda,gamma=1.,
        beta_search=formal.get('beta_search',0.),beta_vs=formal.get('beta_vs',0.),
        beta_com=formal.get('beta_com',MOVEMENT_CONSTRAINT_WEIGHT_COM),
        reward_mode='dinkelbach',task_potential_enabled=bool(method.get('task_potential_enabled',True)),
        c10_penalty_enabled=bool(formal.get('c10_penalty_enabled',False)),
        mu_delay=current_mu,delay_cost_scale_packets=float(formal.get('td3_delay_cost_scale_packets',10.)))
    non_delay=replay._reward_numpy(indices,td3_delay_cost_enabled=False,**options)
    reward=replay._reward_numpy(indices,td3_delay_cost_enabled=enabled,**options)
    scale=float(formal.get('td3_delay_cost_scale_packets',10.))
    if formal.get('delay_constraint_mode','legacy')=='episode_rate_global':
        raw=replay.rate_signed_cost.copy();scaled=float(formal['episode_rate_K_move'])*raw
        effective=current_mu*float(formal['episode_rate_K_move']) if enabled else 0.
        state=rewrite_movement_context(replay.state,effective,current_lambda,replay.rate_context_scales,
            pre_V=replay.rate_pre_V,pre_N=replay.rate_pre_N)
        nxt=rewrite_movement_context(replay.next_state,effective,current_lambda,replay.rate_context_scales,
            pre_V=replay.rate_post_V,pre_N=replay.rate_post_N)
    else:
        raw=replay.deadline_violated_count.astype(np.float32)/scale;scaled=raw.copy()
        state=replay.state.copy();nxt=replay.next_state.copy()
    penalty_scale=float(options['task_potential_enabled'])
    parts=dict(delivered_mbits=replay.delivered_mbits.copy(),mobility_energy_j=replay.total_mobility_energy.copy(),
        lambda_energy_penalty=current_lambda*replay.total_mobility_energy,
        c9_penalty=penalty_scale*MOVEMENT_CONSTRAINT_WEIGHT_C9*replay.c9_penalty,
        com_range_penalty=penalty_scale*MOVEMENT_CONSTRAINT_WEIGHT_COM*replay.com_range_penalty,
        c10_penalty=penalty_scale*MOVEMENT_CONSTRAINT_WEIGHT_C10*replay.c10_penalty*float(options['c10_penalty_enabled']),
        delay_raw_cost=raw,delay_scaled_cost=scaled,delay_weighted_cost=current_mu*scaled*float(enabled),
        non_delay_reward=non_delay,reward=reward,not_done=replay.not_done.copy())
    if not np.allclose(non_delay-parts['delay_weighted_cost'],reward,rtol=1e-6,atol=1e-5):
        raise ValueError('delay component does not reconcile with original replay reward reconstruction')
    return state,nxt,parts


def bellman_batch(networks,state,action,nxt,not_done,next_mask,reward,*,policy_noise,noise_clip,gamma,noise_seed):
    import torch
    from centralized_movement import project_joint_action
    if gamma!=1.:raise ValueError('pilot TD3 diagnostic requires original gamma=1')
    generator=torch.Generator(device='cpu');generator.manual_seed(int(noise_seed))
    arrays=[torch.as_tensor(value,device='cpu') for value in (state,action,nxt,not_done,next_mask,reward)]
    s,a,ns,nd,mask,r=arrays
    with torch.no_grad():
        raw=networks['actor_target'](ns)
        noise=torch.randn(a.shape,dtype=a.dtype,device='cpu',generator=generator)*float(policy_noise)
        noise=noise.clamp(-float(noise_clip),float(noise_clip))
        noise=noise*mask.unsqueeze(-1).expand(*mask.shape,3).reshape_as(noise).to(dtype=noise.dtype)
        target_action=project_joint_action(raw+noise,movement_mask=mask)
        tq1=networks['critic_1_target'](ns,target_action);tq2=networks['critic_2_target'](ns,target_action)
        target=r+nd*float(gamma)*torch.minimum(tq1,tq2)
        q1=networks['critic_1'](s,a);q2=networks['critic_2'](s,a)
    values=dict(q1=q1,q2=q2,target_q1=tq1,target_q2=tq2,bellman_target=target,
        td_error_q1=q1-target,td_error_q2=q2-target,raw_target_action=raw,
        target_smoothed_action=target_action,target_policy_noise=noise)
    return {key:value.detach().cpu().numpy().copy() for key,value in values.items()}


def inspect(full_checkpoint,output,*,model_checkpoint=None,samples=256,sample_seed=DEFAULT_SAMPLE_SEED,noise_seed=DEFAULT_NOISE_SEED):
    import torch
    if torch.cuda._is_compiled():raise RuntimeError('use the isolated CPU launcher; never query this checkpoint on CUDA')
    torch.set_num_threads(1)
    from training_checkpoint import _validate_checkpoint_schema
    from td3 import Actor,Critic
    full=Path(full_checkpoint).resolve();out=Path(output).resolve()
    model=(Path(model_checkpoint).resolve() if model_checkpoint else full.parent.parent/'models'/full.name)
    if out.exists():raise FileExistsError('use a new diagnostic output directory')
    if out.is_relative_to(full) or out.is_relative_to(model):raise ValueError('diagnostics must not write inside original checkpoints')
    files=[full/name for name in ('metadata.json','training_state.pt','joint_replay.npz','routing_replay.npz')]
    files += [model/name for name in ('metadata.json','models.pt')]
    before={str(path):sha(path) for path in files}
    metadata=read(full/'metadata.json');model_metadata=read(model/'metadata.json')
    for item in (metadata,model_metadata):_validate_checkpoint_schema(item)
    if metadata['episode']!=model_metadata['episode']:raise ValueError('model and full checkpoint episode differ')
    payload=torch.load(full/'training_state.pt',map_location='cpu',weights_only=False)
    model_payload=torch.load(model/'models.pt',map_location='cpu',weights_only=False)
    formal=metadata['experiment']['formal_config']
    if json.dumps(payload['formal_config'],sort_keys=True)!=json.dumps(formal,sort_keys=True):
        raise ValueError('full payload/formal metadata differ')
    states=payload['networks']['td3']
    for name in NETWORK_NAMES:
        other=model_payload['td3'][name]
        if set(states[name])!=set(other) or any(not torch.equal(states[name][key],other[key]) for key in other):
            raise ValueError('full/model network differs: '+name)
    state_dim=int(metadata['movement_state_dim']);action_dim=int(metadata['joint_action_dim'])
    hyper=payload['td3_hyperparameters']
    torch_rng_before=torch.random.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        networks={name:(Actor(state_dim,action_dim,hyper['max_action']) if name.startswith('actor')
            else Critic(state_dim,action_dim,hyper['critic_action_encoding'])) for name in NETWORK_NAMES}
        for name,network in networks.items():
            network.load_state_dict(states[name]);network.eval();network.requires_grad_(False)
    network_before=tensor_hash(networks)
    replay,indices=sampled_replay(full/'joint_replay.npz',payload['replay_metadata']['joint'],formal,samples,sample_seed)
    replay_info=payload['replay_metadata']['joint'];size=int(replay_info['size'])
    total_added=int(replay_info.get('total_added',size));capacity=int(replay_info['max_size'])
    order=((indices-int(replay_info['ptr']))%capacity if size==capacity else indices)
    insertion_numbers=total_added-size+order+1
    source_step_aligned=total_added==int(payload['training_state'].get('total_joint_transitions',-1))
    source_steps=insertion_numbers if source_step_aligned else np.full_like(insertion_numbers,-1)
    parameters=checkpoint_parameters(payload,metadata)
    current_lambda=parameters['lambda_ee'];current_mu=parameters['movement_mu_delay']
    state,nxt,parts=reward_batch(replay,formal,metadata['experiment']['method_spec'],current_lambda,current_mu)
    values=bellman_batch(networks,state,replay.action,nxt,replay.not_done,replay.next_movement_mask,parts['reward'],
        policy_noise=hyper['policy_noise'],noise_clip=hyper['noise_clip'],gamma=hyper['gamma'],noise_seed=noise_seed)
    unchanged=tensor_hash(networks)==network_before
    rng_unchanged=torch.equal(torch_rng_before,torch.random.get_rng_state())
    after={str(path):sha(path) for path in files}
    if before!=after or not unchanged or not rng_unchanged:raise AssertionError('read-only model/checkpoint/RNG invariant failed')
    summary=dict(schema='preselection-offline-in-replay-bellman-v1',status='COMPLETED',
        created_utc=datetime.now(timezone.utc).isoformat(),checkpoint_episode=int(metadata['episode'])+1,
        delay_constraint_mode=formal.get('delay_constraint_mode','legacy'),full_checkpoint=str(full),model_checkpoint=str(model),
        input_sha256_before=before,input_sha256_after=after,checkpoint_files_unchanged=True,
        offline_networks_unchanged=unchanged,process_torch_rng_unchanged=rng_unchanged,
        checkpoint_rng_restored=False,gradient_updates=0,backward_calls=0,environment_rollouts=0,
        replay_size=int(payload['replay_metadata']['joint']['size']),sample_count=len(indices),max_sample_budget=MAX_SAMPLES,
        replay_insertion_counter_matches_environment_steps=source_step_aligned,
        source_global_movement_step_definition='ring insertion number if replay.total_added equals total_joint_transitions; -1 otherwise',
        sampling='local NumPy Generator; uniform without replacement over saved replay rows',sample_seed=sample_seed,
        target_noise_seed=noise_seed,target_noise_source='independent local CPU torch.Generator; original policy_noise/clip/mask/projection',
        cost_parameters=dict(**parameters,
            routing_lambda_cost=float(payload['networks']['ddqn']['constraint_state']['lambda_cost']),
            K_move=formal.get('episode_rate_K_move'),parameter_time='checkpoint current after completed episode; next-episode relabel, not necessarily the parameters of the last historical optimizer update'),
        hyperparameters=hyper,checkpoint_training_counters=payload['td3_counters'],
        metrics={key:distribution(value) for key,value in {**parts,**{k:v for k,v in values.items() if v.shape[-1]==1}}.items()},
        td_error_definition='current Q - [current-parameter reconstructed reward + not_done * gamma * min(target Q1,target Q2)]',
        terminal_rows_in_sample=int(np.sum(replay.not_done==0)),
        interpretation='bounded in-sample Bellman diagnostic on historical joint-policy replay; not Q truth or held-out action ranking',
        limitations=['No environment continuation is evaluated; historical movement/routing distributions can differ from the current target policy.',
            'TD error depends on the checkpoint target networks and one saved smoothing-noise realization; small loss does not prove correct action ranking.',
            'The post-episode current mu relabel may differ from the last training update; no historical EE gap or causal improvement is inferred.',
            'Component distributions describe sampled movement intervals, not complete episodic return distributions.'])
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'samples.npz',source_replay_indices=indices,state=state,next_state=nxt,
        source_global_movement_steps=source_steps,
        source_replay_insertion_numbers=insertion_numbers,
        replay_action=replay.action,next_movement_mask=replay.next_movement_mask,**parts,**values)
    summary['samples_sha256']=sha(out/'samples.npz')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(status='COMPLETED',samples=len(indices),output=str(out),checkpoint_files_unchanged=True,updates=0)),flush=True)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-checkpoint',required=True,type=Path)
    parser.add_argument('--model-checkpoint',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--samples',type=int,default=256)
    parser.add_argument('--sample-seed',type=int,default=DEFAULT_SAMPLE_SEED)
    parser.add_argument('--noise-seed',type=int,default=DEFAULT_NOISE_SEED)
    parser.add_argument('--wait-seconds',type=float,default=0.,help='bounded read-only wait for the specified own full/model checkpoint files')
    parser.add_argument('--parameter-preflight-only',action='store_true',help='read metadata/full state only; no replay, network query or rollout')
    args=parser.parse_args(argv)
    if args.parameter_preflight_only:
        parameter_preflight(args.full_checkpoint,args.output)
        return
    if not np.isfinite(args.wait_seconds) or args.wait_seconds<0:parser.error('wait-seconds must be finite and nonnegative')
    full=args.full_checkpoint.resolve()
    model=args.model_checkpoint.resolve() if args.model_checkpoint else full.parent.parent/'models'/full.name
    paths=[full/name for name in ('metadata.json','training_state.pt','joint_replay.npz','routing_replay.npz')]
    paths += [model/name for name in ('metadata.json','models.pt')]
    if args.wait_seconds and not all(path.is_file() for path in paths):
        print(json.dumps(dict(status='WAITING_FOR_SPECIFIED_CHECKPOINT',full_checkpoint=str(full),max_wait_seconds=args.wait_seconds)),flush=True)
        deadline=time.monotonic()+args.wait_seconds
        while not all(path.is_file() for path in paths):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('specified own checkpoint did not become available within the bounded wait')
            time.sleep(min(2.,remaining))
    inspect(args.full_checkpoint,args.output,model_checkpoint=args.model_checkpoint,samples=args.samples,
            sample_seed=args.sample_seed,noise_seed=args.noise_seed)


if __name__=='__main__':main()
