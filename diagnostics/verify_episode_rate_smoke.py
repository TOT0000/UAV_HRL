"""Independently audit a real500s smoke checkpoint; never perform updates.

Run through cpu_diagnosis_launcher.py. Only local smoke artifacts are loaded;
raw replay/count/context/reward checks are independent NumPy formulas.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback
import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def quantization_bound(array):
    """Half-ULP bound on original binary64 values stored as binary32."""
    return .5*math.fsum(np.spacing(np.abs(np.asarray(array,dtype=np.float32))).astype(np.float64).reshape(-1))


def verify(run_directory,episode,previous_checkpoint=None):
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled() or torch.version.cuda is not None:
        raise RuntimeError('requires the isolated verified2.13.0+cpu runtime')
    started=datetime.now(timezone.utc).isoformat();issues=[]
    def require(ok,name,**detail):
        if not ok:issues.append({'check':name,**detail})
    run=Path(run_directory).resolve();checkpoint=run/'checkpoints/full'/f'ep_{episode:04d}'
    summary_path=run/('summary.json' if episode==1 else 'resume_summary.json')
    input_paths=[checkpoint/name for name in ('metadata.json','training_state.pt','joint_replay.npz','routing_replay.npz')]
    input_paths.extend([summary_path,run/('config.json' if episode==1 else 'resume_config.json')])
    if previous_checkpoint:
        input_paths.extend(Path(previous_checkpoint)/name for name in ('metadata.json','training_state.pt','joint_replay.npz','routing_replay.npz'))
    before={str(path):sha(path) for path in input_paths}
    metadata=load(checkpoint/'metadata.json');summary=load(summary_path)
    payload=torch.load(checkpoint/'training_state.pt',map_location='cpu',weights_only=False)
    state=payload['training_state'];formal=payload['formal_config'];replay_meta=payload['replay_metadata']
    with np.load(checkpoint/'routing_replay.npz',allow_pickle=False) as archive:r={k:archive[k] for k in archive.files}
    with np.load(checkpoint/'joint_replay.npz',allow_pickle=False) as archive:m={k:archive[k] for k in archive.files}
    require(metadata['checkpoint_type']=='full-resume' and metadata['episode']==episode-1,'checkpoint identity')
    require(formal['delay_constraint_mode']=='episode_rate_global' and metadata['delay_constraint_mode']=='episode_rate_global','new-mode checkpoint contract')
    require(formal['episode_seconds']==500 and formal['routing_slot_seconds']==.25 and summary['true_horizon_seconds']==500,'true500s/2000slot horizon')
    require(metadata['movement_state_dim']==623 and metadata['routing_state_dim']==147 and metadata['routing_context_dimension']==4,'current state/context dimensions')
    require(metadata['routing_state_schema_version']=='routing-episode-rate-context-v2' and metadata['routing_ddqn_gamma']==1 and metadata['movement_agent_gamma']==1,'finite-horizon state and gamma1')
    require(summary['status']=='COMPLETED' and summary['engineering_smoke_only'] is True,'completed engineering-only summary')
    metrics=summary['episode_metrics'];ledger=state['episode_rate_global_state']['ledger']
    require(ledger['next_slot_index']==2000 and ledger['terminal'] is True and state['episode_rate_global_state']['routing_pending']=={} and state['episode_rate_global_state']['movement_pending'] is None,'true terminal and drained pending chains')
    require(state['total_joint_transitions']==500*episode and state['global_routing_slot']==2000*episode,'restored/global environment counters')
    n_uav=int(metadata['num_uav']);epoch=episode-1
    ri=np.flatnonzero(r['episode_id'].reshape(-1)==epoch)
    mi=np.flatnonzero(m['episode_id'].reshape(-1)==epoch)
    require(len(ri)==2000*n_uav and len(mi)==500,'current episode raw replay rows',routing=len(ri),movement=len(mi))
    for label,arrays,indices in (('routing',r,ri),('movement',m,mi)):
        require(all(arrays[key].dtype==np.int64 for key in ('rate_pre_V','rate_pre_N','rate_post_V','rate_post_N')),'raw count dtype int64',layer=label)
        require(arrays['rate_signed_cost'].dtype==np.float64,'raw signed c dtype float64',layer=label)
        require(np.isfinite(arrays['state'][indices]).all() and np.isfinite(arrays['next_state'][indices]).all(),'finite core state/context',layer=label)
        K=formal['episode_rate_K_route' if label=='routing' else 'episode_rate_K_move']
        require((arrays['rate_mode'][indices]==1).all() and (arrays['rate_K'][indices]==K).all(),'stored mode/fixedK',layer=label)
        require(np.array_equal(arrays['rate_terminal'][indices],arrays['not_done'][indices]==0),'terminal/not_done agreement',layer=label)
        pre_v,pre_n,post_v,post_n=(arrays[k][indices].reshape(-1) for k in ('rate_pre_V','rate_pre_N','rate_post_V','rate_post_N'))
        require((pre_v>=0).all() and (pre_n>=pre_v).all() and (post_v>=pre_v).all() and (post_n>=pre_n).all()
                and (post_n>=post_v).all() and (post_v-pre_v<=post_n-pre_n).all(),'same-deadline-cohort count invariants',layer=label)
        D_before=np.divide(pre_v,pre_n,out=np.zeros(len(indices),dtype=np.float64),where=pre_n>0)
        D_after=np.divide(post_v,post_n,out=np.zeros(len(indices),dtype=np.float64),where=post_n>0)
        expected=D_after-D_before-.05*arrays['rate_terminal'][indices].reshape(-1)*(post_n>0)
        error=float(np.max(np.abs(arrays['rate_signed_cost'][indices].reshape(-1)-expected)))
        require(error<=1e-12,'raw cost independently reconstructed',layer=label,max_abs_error=error)
    # Order by the actual raw identity rather than assuming physical replay order.
    ri=ri[np.lexsort((r['sender_id'][ri],r['slot_index'][ri]))]
    mi=mi[np.argsort(m['td3_step'][mi,0])]
    expected_slots=np.repeat(np.arange(2000),n_uav);expected_senders=np.tile(np.arange(n_uav),2000)
    require(np.array_equal(r['slot_index'][ri],expected_slots) and np.array_equal(r['sender_id'][ri],expected_senders),'exact2000slots x each sender once')
    require(np.array_equal(m['td3_step'][mi,0],np.arange(500)),'exact500 movement intervals')
    global_rows=ri[::n_uav]
    for field in ('rate_signed_cost','rate_pre_V','rate_pre_N','rate_post_V','rate_post_N','rate_terminal','rate_K','reward'):
        values=r[field][ri,0].reshape(2000,n_uav)
        require(np.array_equal(values,np.repeat(values[:,:1],n_uav,axis=1)),'all senders share one global slot value',field=field)
    flat=lambda arrays,name,indices:arrays[name][indices].reshape(-1)
    v0,n0,v1,n1=(flat(r,key,global_rows) for key in ('rate_pre_V','rate_pre_N','rate_post_V','rate_post_N'))
    raw_c=flat(r,'rate_signed_cost',global_rows)
    require((v0[0],n0[0])==(0,0) and np.array_equal(v0[1:],v1[:-1]) and np.array_equal(n0[1:],n1[:-1]),'causal slot count continuity')
    require((int(v1[-1]),int(n1[-1]))==(ledger['V'],ledger['N']),'slot endpoints match persisted ledger')
    canonical=state['packet_engine_state']
    require((ledger['V'],ledger['N'])==(canonical['system_violated_packets'],canonical['system_eligible_packets']),'deadline-window/canonical terminal population conservation')
    target=ledger['V']/ledger['N']-.05 if ledger['N'] else 0.
    c_sum=math.fsum(raw_c)
    require(abs(c_sum-target)<=1e-10 and abs(ledger['signed_cost_sum']-target)<=1e-10,'sumc telescopes once per slot',sum_c=c_sum,expected=target)
    require(np.array_equal(r['slot_index'][ri[r['rate_terminal'][ri,0]]],np.full(n_uav,1999)),'only last slot has terminal sender rows')
    require(np.array_equal(m['td3_step'][mi[m['rate_terminal'][mi,0]],0],[499]),'only last movement interval terminal')
    for name,slot_values in [('rate_pre_V',v0[::4]),('rate_pre_N',n0[::4]),('rate_post_V',v1[3::4]),('rate_post_N',n1[3::4])]:
        require(np.array_equal(flat(m,name,mi),slot_values),'slot/movement endpoint aggregation',field=name)
    interval_c=np.asarray([math.fsum(raw_c[i:i+4]) for i in range(0,2000,4)])
    require(np.allclose(flat(m,'rate_signed_cost',mi),interval_c,rtol=0,atol=1e-12),'four slots aggregate to each movement C')
    require(np.array_equal(flat(m,'deadline_eligible_count',mi),n1[3::4]-n0[::4]) and np.array_equal(flat(m,'deadline_violated_count',mi),v1[3::4]-v0[::4]),'raw interval N/V agree with four cohort slots')
    require(np.array_equal(r['next_state'][ri].reshape(2000,n_uav,-1)[:-1],r['state'][ri].reshape(2000,n_uav,-1)[1:]),'actual next-slot physical/context state chain')
    require(np.array_equal(m['next_state'][mi[:-1]],m['state'][mi[1:]]),'actual next-movement state chain')
    decomposition=metrics['movement_reward_decomposition'];rate_metrics=metrics['episode_rate_global']
    mu=float(rate_metrics['mu_used']);lam=float(rate_metrics['lambda_cost_used']);lambda_ee=float(decomposition['lambda_EE'])
    scales=(float(formal['episode_rate_count_scale']),float(formal['episode_rate_coefficient_scale']),float(formal['episode_rate_lambda_scale']))
    context_errors={}
    for label,arrays,indices in (('routing',r,ri),('movement',m,mi)):
        for location,prefix in (('state','pre'),('next_state','post')):
            actual=arrays[location][indices,-4:]
            count_v=arrays[f'rate_{prefix}_V'][indices,0]/scales[0];count_n=arrays[f'rate_{prefix}_N'][indices,0]/scales[0]
            if label=='routing':
                clock=(500-(r['slot_index'][indices]+(location=='next_state'))*.25)/500
                expected=np.stack((count_v,count_n,np.full(len(indices),lam*formal['episode_rate_K_route']/scales[1]),clock),axis=1)
            else:
                expected=np.stack((count_v,count_n,np.full(len(indices),mu*formal['episode_rate_K_move']/scales[1]),np.full(len(indices),lambda_ee/scales[2])),axis=1)
                clock=(500-(m['td3_step'][indices,0]+(location=='next_state')))/500
                require(np.array_equal(arrays[location][indices,618],clock.astype(np.float32)),'movement base remaining-time clock',location=location)
            error=float(np.max(np.abs(actual-expected.astype(np.float32))))
            context_errors[label+'_'+location]=error
            require(error==0,'stored context coefficient/count/clock matches episode-used parameters',layer=label,location=location,max_abs_error=error)
    # Reconstruct reward from raw replay, retaining a quantitative binary32 storage bound.
    weights=formal['effective_movement_constraint_penalty_weights']
    B=flat(m,'delivered_mbits',mi);E=flat(m,'total_mobility_energy',mi)
    penalty_terms=[(weights['c9'],flat(m,'c9_penalty',mi)),(weights['c10'],flat(m,'c10_penalty',mi)),(weights['com_range'],flat(m,'com_range_penalty',mi))]
    F=math.fsum(B.astype(np.float64))-lambda_ee*math.fsum(E.astype(np.float64))-sum(w*math.fsum(arr.astype(np.float64)) for w,arr in penalty_terms)
    cost=mu*formal['episode_rate_K_move']*math.fsum(flat(m,'rate_signed_cost',mi))
    reconstructed=F-cost
    tolerance=quantization_bound(B)+abs(lambda_ee)*quantization_bound(E)+sum(abs(w)*quantization_bound(a) for w,a in penalty_terms)+1e-8
    actual_reward=float(decomposition['final_movement_reward_sum']);reward_error=abs(reconstructed-actual_reward)
    require(reward_error<=tolerance,'raw replay reconstructs online reward within binary32 bound',actual=actual_reward,reconstructed=reconstructed,abs_error=reward_error,bound=tolerance)
    require(abs(cost-float(decomposition['weighted_delay_cost_sum']))<=1e-10 and abs(cost-rate_metrics['movement_weighted_cost_sum'])<=1e-10,'single new delay term accounting')
    route_reward=math.fsum(flat(r,'reward',global_rows));route_actual=metrics['routing_reward_total']
    require(abs(route_reward-route_actual)<=quantization_bound(flat(r,'reward',global_rows))+1e-8,'routing global reward counted once per slot',raw_reward=route_reward,summary_reward=route_actual)
    require(not any(name.startswith('path_cost_') for name in r) and replay_meta['routing']['path_cost_total_added']==0 and replay_meta['routing']['path_cost_size']==0 and rate_metrics['legacy_packet_count_cost_active'] is False,'legacy packet cost replay excluded')
    counters=payload['td3_counters'];ddqn=payload['ddqn_state']
    require(counters['critic_updates']>0 and counters['actor_updates']>0 and ddqn['training_updates']>0,'actual learner counters positive')
    require(counters['critic_updates']==summary['critic_updates'] and counters['actor_updates']==summary['actor_updates'],'summary and checkpoint learner counts')
    optimizer_steps={}
    for layer,optimizer,expected in [('actor',payload['td3_optimizers']['actor'],counters['actor_updates']),('critic1',payload['td3_optimizers']['critic_1'],counters['critic_updates']),('critic2',payload['td3_optimizers']['critic_2'],counters['critic_updates']),
                                     ('routing_reward',payload['ddqn_optimizers']['reward'],ddqn['reward_optimizer_update_count']),('routing_cost',payload['ddqn_optimizers']['cost'],ddqn['cost_optimizer_update_count'])]:
        steps=sorted({int(v['step'].item() if hasattr(v['step'],'item') else v['step']) for v in optimizer['state'].values()})
        optimizer_steps[layer]=steps;require(steps==[expected] and expected>0,'optimizer step tensors corroborate update counters',layer=layer,steps=steps,expected=expected)
    previous_comparison=None
    if previous_checkpoint:
        previous=torch.load(Path(previous_checkpoint)/'training_state.pt',map_location='cpu',weights_only=False)
        old_state=previous['training_state'];old_constraints=previous['ddqn_state']['constraint_state']
        require(state['total_joint_transitions']==old_state['total_joint_transitions']+500 and state['global_routing_slot']==old_state['global_routing_slot']+2000,'resume global counters advanced without warmup reset')
        require(mu==old_state['td3_delay_cost_state']['current_mu_delay'] and lam==old_constraints['lambda_cost'],'resumed episode starts with previous after-episode multipliers')
        require(counters['critic_updates']>previous['td3_counters']['critic_updates'] and counters['actor_updates']>previous['td3_counters']['actor_updates'],'resume learner counts advanced')
        old_lifecycle=old_state['movement_training_lifecycle'];new_lifecycle=state['movement_training_lifecycle']
        behavior_before=old_lifecycle['behavior_source_counts'];behavior_after=new_lifecycle['behavior_source_counts']
        require(behavior_after['random']==behavior_before['random'] and behavior_after['actor']==behavior_before['actor']+500,'resume does not restart behavior warmup',before=behavior_before,after=behavior_after)
        first_fields=('first_critic_update','first_actor_update','first_actor_control','first_actor_control_with_active_uav')
        require(all(new_lifecycle[key]==old_lifecycle[key] for key in first_fields),'first learner/control activation points preserved on resume')
        require(counters['critic_updates']==previous['td3_counters']['critic_updates']+500 and counters['actor_updates']==previous['td3_counters']['actor_updates']+250,'no resumed gradient warmup or reset cadence')
        require(state['routing_optimizer_update_count']==old_state['routing_optimizer_update_count']+500 and state['routing_epsilon_decay_start_slot']==old_state['routing_epsilon_decay_start_slot'],'routing update/exploration cadence restored')
        prefix_checks={}
        for layer,arrays,filename in (('movement',m,'joint_replay.npz'),('routing',r,'routing_replay.npz')):
            with np.load(Path(previous_checkpoint)/filename,allow_pickle=False) as old_arrays:
                prefix_checks[layer]=all(name in arrays and arrays[name].dtype==old_arrays[name].dtype
                    and arrays[name][:len(old_arrays[name])].shape==old_arrays[name].shape
                    and arrays[name][:len(old_arrays[name])].tobytes()==old_arrays[name].tobytes() for name in old_arrays.files)
            require(prefix_checks[layer],'previous replay prefix restored bit-exact and retained after resumed collection',layer=layer)
        previous_comparison={'checkpoint':str(Path(previous_checkpoint).resolve()),'previous_counters':previous['td3_counters'],'current_counters':counters,
            'previous_after_mu':old_state['td3_delay_cost_state']['current_mu_delay'],'resumed_used_mu':mu,'previous_after_lambda':old_constraints['lambda_cost'],'resumed_used_lambda':lam,
            'behavior_source_counts_before':behavior_before,'behavior_source_counts_after':behavior_after,'first_activation_points_preserved':all(new_lifecycle[key]==old_lifecycle[key] for key in first_fields),
            'previous_replay_prefix_bit_exact':prefix_checks,'new_gradient_updates':{'critic':counters['critic_updates']-previous['td3_counters']['critic_updates'],'actor':counters['actor_updates']-previous['td3_counters']['actor_updates']}}
    forbidden=[]
    for path in run.rglob('*'):
        if path.is_file() and any(part in ('routing_cost_audit','packet_outcomes','movement_diagnostics') for part in path.parts):forbidden.append(str(path))
    require(not forbidden and formal['collect_packet_outcomes'] is False and formal['routing_cost_audit'] is False and formal['record_movement_diagnostics'] is False and formal['routing_training_diagnostics'] is False,'no detailed per-packet/legacy diagnostic output',files=forbidden)
    require(not canonical.get('active_packets') and 'packet_outcomes' not in canonical,'terminal packet checkpoint carries no packet outcome table')
    hashes_after={path:sha(path) for path in before}
    require(hashes_after==before,'smoke input artifacts unchanged by read-only audit')
    unit_scale=summary.get('uncalibrated_identity_routing_scale_for_engineering_only') is True
    if unit_scale:require(formal['episode_rate_K_route']==1 and summary['routing_calibration_status']=='INSUFFICIENT','unit routing scale explicitly engineering-only')
    return {'schema':'episode-rate-global-smoke-verification-v1','status':'PASSED' if not issues else 'FAILED','issue_count':len(issues),'issues':issues,
        'started_at_utc':started,'finished_at_utc':datetime.now(timezone.utc).isoformat(),'run_directory':str(run),'checkpoint':str(checkpoint),'episode':episode,
        'engineering_smoke_only':True,'uncalibrated_identity_routing_scale_for_engineering_only':unit_scale,'research_calibration_ready':False if unit_scale else None,
        'counts':{'global_slot_cost_rows':2000,'routing_sender_rows':len(ri),'movement_interval_rows':len(mi),'routing_terminal_rows':int(r['rate_terminal'][ri].sum()),'movement_terminal_rows':int(m['rate_terminal'][mi].sum()),'V':ledger['V'],'N':ledger['N']},
        'telescoping':{'raw_slot_sum':c_sum,'raw_interval_sum':math.fsum(interval_c),'expected_D_minus_target':target},'context_max_abs_errors':context_errors,
        'reward_reconstruction':{'online':actual_reward,'raw_replay_reconstructed':reconstructed,'abs_error':reward_error,'float32_quantization_bound':tolerance,'new_weighted_cost':cost,'legacy_counterfactual_cost_not_applied':mu*ledger['V']/formal['td3_delay_cost_scale_packets']},
        'td3_counters':counters,'ddqn_counters':{k:ddqn[k] for k in ('training_updates','reward_optimizer_update_count','cost_optimizer_update_count')},'optimizer_steps':optimizer_steps,
        'previous_checkpoint_comparison':previous_comparison,'input_sha256_before':before,'input_sha256_after':hashes_after,
        'runtime':{'torch_version':torch.__version__,'torch_file':torch.__file__,'cuda_compiled':False,'cuda_version':None},
        'scope':['Raw current-episode replay is checked independently; no training, rollout, optimizer step or model inference.',
            'No debugger/native process-exit evidence is inferred merely from checkpoint completion.',
            'Reward reconstruction uses stored binary32 raw benefit/energy/penalties, with an explicit half-ULP accumulation bound.',
            'Per-packet output absence is checked against known detailed artifact paths and terminal payload fields; replay aggregate queue observations remain permitted.'],
        'verifier_sha256':sha(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--episode',type=int,default=1)
    parser.add_argument('--previous-checkpoint',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:result=verify(args.run_dir,args.episode,args.previous_checkpoint)
    except Exception as error:result={'schema':'episode-rate-global-smoke-verification-v1','status':'FAILED','issue_count':1,'issues':[{'check':'verifier execution','error':str(error),'traceback':traceback.format_exc()}]}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','issue_count','counts','td3_counters','telescoping','reward_reconstruction') if k in result},ensure_ascii=False))
    raise SystemExit(0 if result['status']=='PASSED' else 1)


if __name__=='__main__':main()
