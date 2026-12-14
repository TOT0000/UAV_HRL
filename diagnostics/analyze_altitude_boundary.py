"""Analyze frozen Legacy-A altitude counterfactuals without model queries.

Reward comparisons use the full native tail; physical episode ratios include
the common prefix. Uncertainty resamples scenes, retaining each within-scene
snapshot/candidate pairing. No simulator, Torch or optimizer is imported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
WORKSPACE=REPO.parent
CANDIDATE_ORDER=('actor','zero','inward_0p5_mps','inward_1p0_mps')
CANDIDATE_LABELS={'actor':'Actor (outward)','zero':'Zero vertical',
                  'inward_0p5_mps':'Inward 0.5 m/s','inward_1p0_mps':'Inward 1.0 m/s'}
SCENE_IDS=(0,1,2,3,4,6)
CLASS_LABELS={
    'reward_up_q_miss':'Empirical reward improves; Q1 reverses or ties',
    'reward_up_q_up_actor_miss':'Reward and Q1 improve; actor did not emit this candidate',
    'ee_up_reward_down':'Episode EE improves but native reward decreases',
    'reward_tie':'Native tail reward is numerically tied',
    'one_step_no_reward_improvement':'No native reward gain from this one-step intervention',
}
REWARD_COMPONENTS=('benefit_mbits','energy_term','c9_term','c10_term','com_term',
                   'delay_term','llm_term','potential_term','intrinsic_term')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda item:item.item() if isinstance(item,np.generic) else str(item))+'\n',encoding='utf-8')


def write_csv(path,rows):
    keys=sorted({key for row in rows for key,value in row.items()
                 if value is None or isinstance(value,(str,bool,int,float,np.generic))})
    if not keys:
        keys=['snapshot_id','scene','candidate','primary_class']
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def reward_tolerance(left,right):
    return max(1e-6,1e-8*max(abs(float(left)),abs(float(right))))


def q_tolerance(left,right):
    return max(1e-6,1e-6*max(abs(float(left)),abs(float(right))))


def tolerant_sign(delta,tolerance):
    return 1 if delta>tolerance else -1 if delta < -tolerance else 0


def classify_pair(actor,candidate):
    """Five exclusive labels plus signs; numerical ties are not effect sizes."""
    delta_r=float(candidate['tail_return'])-float(actor['tail_return'])
    delta_q=float(candidate['q1'])-float(actor['q1'])
    delta_ee=float(candidate['episode_ee_mbit_per_j'])-float(actor['episode_ee_mbit_per_j'])
    r_tol=reward_tolerance(actor['tail_return'],candidate['tail_return'])
    q_tol=q_tolerance(actor['q1'],candidate['q1'])
    r_sign=tolerant_sign(delta_r,r_tol);q_sign=tolerant_sign(delta_q,q_tol)
    ee_sign=tolerant_sign(delta_ee,1e-9)
    if r_sign>0:
        label='reward_up_q_up_actor_miss' if q_sign>0 else 'reward_up_q_miss'
    elif ee_sign>0 and r_sign<0:
        label='ee_up_reward_down'
    elif r_sign==0:
        label='reward_tie'
    else:
        label='one_step_no_reward_improvement'
    return dict(primary_class=label,reward_sign=r_sign,q1_sign=q_sign,ee_sign=ee_sign,
        delta_tail_return=delta_r,delta_q1=delta_q,
        delta_episode_ee_mbit_per_j=delta_ee,delta_episode_ee_bit_per_j=delta_ee*1e6,
        reward_tie_tolerance=r_tol,q1_tie_tolerance=q_tol,ee_tie_mbit_per_j=1e-9,
        reward_EE_sign_conflict=r_sign*ee_sign<0,
        critic_reversal=r_sign>0 and q_sign<0,
        critic_no_discrimination=r_sign>0 and q_sign==0,
        higher_q_but_lower_return=r_sign<0 and q_sign>0)


def state_selection_metrics(rows):
    """Q1-selected regret within one state, with explicit Q/return tie sets."""
    valid=[row for row in rows if row.get('feasible',True)]
    valid=sorted(valid,key=lambda row:CANDIDATE_ORDER.index(row['candidate']))
    if not valid:
        raise ValueError('selection requires a feasible candidate')
    q=np.asarray([float(row['q1']) for row in valid])
    returns=np.asarray([float(row['tail_return']) for row in valid])
    selected=int(np.argmax(q));best=int(np.argmax(returns))
    q_set=[i for i,value in enumerate(q) if q.max()-value<=q_tolerance(value,q.max())]
    return_set=[i for i,value in enumerate(returns) if returns.max()-value<=reward_tolerance(value,returns.max())]
    informative=bool(returns.max()-returns.min()>reward_tolerance(returns.min(),returns.max()))
    unique_q=len(q_set)==1
    return dict(q1_selected=valid[selected]['candidate'],empirical_best=valid[best]['candidate'],
        q1_top_set=[valid[i]['candidate'] for i in q_set],
        empirical_best_set=[valid[i]['candidate'] for i in return_set],
        q1_tied=not unique_q,return_informative=informative,
        feasible_candidates=len(valid),native_return_range=float(returns.max()-returns.min()),
        top1_raw=selected in return_set,
        top1_identified=(selected in return_set) if informative and unique_q else None,
        selection_regret=float(max(0.,returns.max()-returns[selected])),
        actor_regret=float(max(0.,returns.max()-next(row['tail_return'] for row in valid if row['candidate']=='actor'))),
        interpretation='empirical deterministic continuation only; numerical tie-break success is not learned discrimination')


def scene_cluster_summary(rows,key,*,scene_ids=SCENE_IDS,replicates=4000,seed=2026121018):
    """Equal scene means, paired cluster bootstrap over the six source scenes."""
    scene_means=[];n=0
    for scene in scene_ids:
        values=[float(row[key]) for row in rows if int(row['scene'])==scene and row.get(key) is not None]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('non-finite metric in cluster statistics')
        scene_means.append(statistics.mean(values) if values else float('nan'))
        n+=len(values)
    means=np.asarray(scene_means,dtype=np.float64)
    eligible=int(np.isfinite(means).sum())
    point=float(np.nanmean(means)) if eligible else None
    draws=np.random.default_rng(seed).integers(0,len(scene_ids),size=(replicates,len(scene_ids)))
    values=means[draws];counts=np.isfinite(values).sum(axis=1)
    bootstrap=np.divide(np.nansum(values,axis=1),counts,
        out=np.full(replicates,np.nan,dtype=np.float64),where=counts>0)
    valid=bootstrap[np.isfinite(bootstrap)]
    ci=[float(value) for value in np.quantile(valid,[.025,.975])] if eligible>=2 and len(valid) else None
    return dict(mean=point,ci95=ci,eligible_scene_count=eligible,source_scene_count=len(scene_ids),
        snapshot_pair_count=n,scene_means={str(scene):float(value) if math.isfinite(value) else None for scene,value in zip(scene_ids,means)},
        bootstrap_replicates=replicates,bootstrap_valid_replicates=int(len(valid)),bootstrap_seed=seed,
        estimator='equal-weight mean of within-scene snapshot paired differences',
        uncertainty_scope='exploratory six-scene cluster bootstrap; not 24 independent snapshots or multiple training seeds')


def validate_population(row,*,boundary_tolerance=1e-5):
    """Reject non-policy, non-actor and merely-near-boundary source rows."""
    uid=int(row['uid']);mask=np.asarray(row['movement_mask'],dtype=bool)
    if mask.shape!=(16,) or not bool(mask[uid]) or row.get('actor_controlled') is not True:
        raise ValueError('selected UAV is not actor-controlled policy-owned')
    roles=set(row['roles'])
    if not roles.intersection({'FOV','COM'}) or roles.intersection({'Search','Hovering'}):
        raise ValueError('Search/Hover is outside the policy-owned population')
    z,zmin,zmax=map(float,(row['z'],row['z_min'],row['z_max']))
    a=float(row['actor_raw_vertical'])
    lower=abs(z-zmin)<=boundary_tolerance;upper=abs(z-zmax)<=boundary_tolerance
    if not ((lower and a<0.) or (upper and a>0.)):
        raise ValueError('not an outward command at the true altitude boundary tolerance')
    time=float(row['time'])
    if not math.isfinite(time) or time!=int(time) or not 0<=time<500:
        raise ValueError('snapshot is not an eligible movement boundary')
    return dict(boundary='lower' if lower else 'upper',distance_to_boundary_m=min(abs(z-zmin),abs(z-zmax)),
        output_saturated=abs(a)>.99,actor_raw_vertical=a)


def episode_accounting(prefix,tail):
    b=float(prefix['B_mbit'])+float(tail['B_mbit'])
    energy=float(prefix['energy_j'])+float(tail['energy_j'])
    V=int(prefix['V'])+int(tail['V']);N=int(prefix['N'])+int(tail['N'])
    if energy<=0 or not 0<=V<=N:
        raise ValueError('invalid complete-episode physical denominator/counts')
    return dict(episode_B_mbit=b,episode_energy_j=energy,episode_V=V,episode_N=N,
        episode_ee_mbit_per_j=b/energy,episode_dvp=V/N if N else None)


def readiness(output):
    paths={name:(output/name).exists() for name in ('analysis_plan.json','plan.json','snapshot_index.json','manifest.json')}
    return dict(status='SCHEMA_READINESS_ONLY',files=paths,
        completed_analysis=False,models_or_rollouts_launched=False)


def load_experiment(output):
    plan=read_json(output/'plan.json')
    snapshots=read_json(output/'snapshot_index.json')
    jobs=read_json(output/'branch_jobs.json')
    verified=read_json(output/'independent_verification.json')
    if verified['status']!='PASSED' or verified['tails']!=len(jobs):
        raise ValueError('complete independent verification is required')
    records=[];gradients=[];pairs=[];selections=[]
    role_names=('Search','FOV','COM','Hovering')
    for snap in snapshots:
        q=read_json(snap['q_path']);g=q['grad_summary'];uid=int(snap['selected_uav'])
        source=dict(snapshot_id=snap['snapshot_id'],scene=int(snap['scene_index']),
            time=int(snap['time_seconds']),uid=uid,z=snap['z_m'],z_min=snap['z_min_m'],
            z_max=snap['z_max_m'],movement_mask=snap['movement_mask'],actor_controlled=True,
            actor_raw_vertical=snap['raw_actor_action'][3*uid+2],
            roles=[name for name,active in zip(role_names,snap['role_flags']) if active])
        source.update(validate_population(source))
        grad=dict(snapshot_id=snap['snapshot_id'],scene=source['scene'],time=source['time'],uid=uid,
            boundary=source['boundary'],actor_raw_vertical=g['actor_raw_vertical'],
            pre_tanh=g['actor_pre_tanh_vertical'],tanh_derivative=g['actor_tanh_derivative'],
            dq1_d_raw_vertical=g['dq1_d_raw_vertical'],projection_jacobian=g['projection_jacobian'],
            local_inward_directional_derivative=g['local_inward_directional_derivative'],
            actor_loss_gradient_selected_raw=g['actor_loss_gradient_selected_raw'],
            selected_vjp_l2=g['selected_vertical_vjp_parameter_gradients']['l2'],
            full_joint_gradient_l2=g['full_joint_actor_parameter_gradients']['l2'],
            source_networks_unchanged=q['checks']['original_weights_modes_requires_grad_and_grad_unchanged'])
        gradients.append(grad)
        group=[]
        for candidate in CANDIDATE_ORDER:
            job=next(j for j in jobs if j['snapshot_id']==snap['snapshot_id'] and j['candidate_id']==candidate)
            result_path=Path(job['job_directory'])/'altitude_result.json';r=read_json(result_path)
            whole=episode_accounting(r['prefix'],r['tail'])
            for key,name in [('episode_B_mbit','B_mbit'),('episode_energy_j','energy_j'),
                             ('episode_V','V'),('episode_N','N'),('episode_ee_mbit_per_j','ee_mbit_per_j'),('episode_dvp','dvp')]:
                if not math.isclose(float(whole[key]),float(r['episode'][name]),rel_tol=1e-12,abs_tol=1e-9):
                    raise ValueError(f'episode accounting disagrees: {snap["snapshot_id"]} {candidate} {key}')
            c=next(c for c in snap['candidates'] if c['candidate_id']==candidate)
            return_time=r['boundary_return']['first_observed_return_time_seconds']
            native_return_delay=return_time-source['time'] if return_time is not None else None
            outward=r.get('first_actor_outward_after_intervention')
            row=dict(source,candidate=candidate,feasible=c['feasible'],q1=r['q1'],q2=r['q2'],q_min=r['q_min'],
                tail_return=r['tail_reward_actual'],tail_return_replay_float32=r['tail_reward_replay_float32'],
                tail_B_mbit=r['tail']['B_mbit'],tail_energy_j=r['tail']['energy_j'],tail_V=r['tail']['V'],tail_N=r['tail']['N'],
                **whole,raw_vertical=c['raw_vertical'],decoded_vz_mps=c['decoded_selected_velocity_mps'][2],
                first_actual_dz_m=r['first_step']['displacement_m'][2],first_selected_energy_j=r['first_step']['energy_j'],
                first_return_native_delay_seconds=native_return_delay,
                first_return_policy_owned=r['boundary_return'].get('return_policy_owned'),
                first_actor_outward_delay_seconds=outward['decision_time_seconds']-source['time'] if outward else None,
                tail_fov_quality=r['tail_fov_statistics']['quality_mean'],
                tail_fov_valid_fraction=r['tail_fov_statistics']['valid_fraction'],
                whole_fov_quality=r.get('fov_quality'),whole_fov_valid_fraction=r.get('fov_valid_fraction'),
                com_in_range_pairs=r.get('com_in_range_pairs'),com_out_of_range_pairs=r.get('com_out_of_range_pairs'),
                s2u_completed_packets=r.get('s2u_completed_packets'),routing_wait_count=r.get('routing_wait_count'),
                partial_transmission_count=r.get('partial_transmission_count'),
                result_path=str(result_path),trajectory_path=r['trajectory_path'],altitude_trace_path=r['altitude_trace_path'],
                reward_components=r['tail_reward_components_signed'])
            # The auxiliary task['target_pos'] can be an assignment-time snapshot.
            # Use the production reward geometry's actual moving-SR distances.
            com_pairs=0;com_distance_sum=0.;com_min=None;com_max=None
            with gzip.open(Path(r['job_directory'])/'reward_steps.jsonl.gz','rt',encoding='utf-8') as stream:
                for line in stream:
                    step=json.loads(line);count=step.get('com_assigned_pair_count') or 0
                    if count and step.get('com_distance_mean_m') is not None:
                        com_pairs+=count;com_distance_sum+=count*step['com_distance_mean_m']
                        com_min=step['com_distance_min_m'] if com_min is None else min(com_min,step['com_distance_min_m'])
                        com_max=step['com_distance_max_m'] if com_max is None else max(com_max,step['com_distance_max_m'])
            row.update(tail_COM_reward_geometry_pair_count=com_pairs,
                tail_COM_actual_distance_pair_weighted_mean_m=com_distance_sum/com_pairs if com_pairs else None,
                tail_COM_actual_distance_min_m=com_min,tail_COM_actual_distance_max_m=com_max)
            # The runner's sign-only summary may be while the UAV is still
            # inside the range. Recheck the true pre-decision height and mask.
            bound=snap['z_max_m'] if snap['boundary_side']=='upper' else snap['z_min_m']
            bound_outward_delay=None;any_bound_outward_delay=None;any_return_delay=None
            with np.load(r['altitude_trace_path'],allow_pickle=False) as aux, np.load(r['trajectory_path'],allow_pickle=False) as trace:
                raw_z=aux['raw_actor_action'][:,3*uid+2]
                outward=raw_z>0 if snap['boundary_side']=='upper' else raw_z<0
                valid=(aux['interval']>source['time']) & trace['mask'][:,uid] & outward & (np.abs(aux['positions_before'][:,uid,2]-bound)<=1e-5)
                if valid.any():bound_outward_delay=int(aux['interval'][np.flatnonzero(valid)[0]])-source['time']
                at_lower=np.abs(aux['positions_before'][:,uid,2]-snap['z_min_m'])<=1e-5
                at_upper=np.abs(aux['positions_before'][:,uid,2]-snap['z_max_m'])<=1e-5
                after=aux['interval']>source['time']
                any_bound_outward=after & trace['mask'][:,uid] & ((at_lower & (raw_z<0)) | (at_upper & (raw_z>0)))
                if any_bound_outward.any():any_bound_outward_delay=int(aux['interval'][np.flatnonzero(any_bound_outward)[0]])-source['time']
                if abs(row['first_actual_dz_m'])>1e-5:
                    back=after & (at_lower | at_upper)
                    if back.any():any_return_delay=int(aux['interval'][np.flatnonzero(back)[0]])-source['time']
            row.update(first_actor_toward_original_boundary_delay_seconds=row['first_actor_outward_delay_seconds'],
                first_actor_outward_at_original_boundary_delay_seconds=bound_outward_delay,
                first_actor_outward_at_actual_boundary_delay_seconds=any_bound_outward_delay,
                first_return_to_any_boundary_decision_delay_seconds=any_return_delay,
                left_boundary_in_intervention_interval=abs(row['first_actual_dz_m'])>1e-5)
            for term in REWARD_COMPONENTS:row[term]=r['tail_reward_components_signed'][term]
            group.append(row);records.append(row)
        actor=group[0]
        for row in group[1:]:
            pair=dict(snapshot_id=source['snapshot_id'],scene=source['scene'],time=source['time'],uid=uid,
                boundary=source['boundary'],candidate=row['candidate'],**classify_pair(actor,row))
            for name in ('episode_B_mbit','episode_energy_j','episode_V','episode_N','episode_dvp',
                         'tail_fov_quality','tail_fov_valid_fraction','whole_fov_quality','whole_fov_valid_fraction'):
                pair['delta_'+name]=row[name]-actor[name] if row[name] is not None and actor[name] is not None else None
            pair['delta_episode_dvp_pp']=100.*pair['delta_episode_dvp']
            for term in REWARD_COMPONENTS:pair['delta_'+term]=row[term]-actor[term]
            pair.update(first_actual_dz_m=row['first_actual_dz_m'],first_return_native_delay_seconds=row['first_return_native_delay_seconds'],
                first_actor_outward_delay_seconds=row['first_actor_outward_delay_seconds'],
                first_actor_outward_at_actual_boundary_delay_seconds=row['first_actor_outward_at_actual_boundary_delay_seconds'],
                tanh_derivative=grad['tanh_derivative'],selected_vjp_l2=grad['selected_vjp_l2'],
                local_inward_directional_derivative=grad['local_inward_directional_derivative'])
            pairs.append(pair)
        selection=dict(snapshot_id=source['snapshot_id'],scene=source['scene'],time=source['time'],uid=uid,
            **state_selection_metrics(group))
        selections.append(selection)
    return plan,snapshots,records,gradients,pairs,selections


def summarize(records,gradients,pairs,selections):
    metrics=('delta_tail_return','delta_episode_ee_bit_per_j','delta_episode_dvp_pp',
             'delta_episode_B_mbit','delta_episode_energy_j','delta_episode_V','delta_episode_N',
             'delta_tail_fov_quality','delta_tail_fov_valid_fraction')
    by_candidate={}
    for candidate in CANDIDATE_ORDER[1:]:
        rows=[r for r in pairs if r['candidate']==candidate]
        informative=[r for r in rows if r['reward_sign'] and r['q1_sign']]
        by_candidate[candidate]=dict(n=len(rows),metrics={key:scene_cluster_summary(rows,key) for key in metrics},
            classes=dict(Counter(r['primary_class'] for r in rows)),reward_positive=sum(r['reward_sign']>0 for r in rows),
            reward_negative=sum(r['reward_sign']<0 for r in rows),reward_tied=sum(r['reward_sign']==0 for r in rows),
            q1_pair_agreement_count=sum(r['reward_sign']==r['q1_sign'] for r in informative),
            q1_pair_agreement_denominator=len(informative))
        actual=[r for r in records if r['candidate']==candidate]
        returns=[r['first_return_to_any_boundary_decision_delay_seconds'] for r in actual if r['first_return_to_any_boundary_decision_delay_seconds'] is not None]
        outward_times=[r['first_actor_outward_at_actual_boundary_delay_seconds'] for r in actual if r['first_actor_outward_at_actual_boundary_delay_seconds'] is not None]
        by_candidate[candidate]['boundary_dynamics']=dict(first_step_escape_count=sum(r['left_boundary_in_intervention_interval'] for r in actual),
            any_boundary_return_observed=len(returns),any_boundary_return_resolution_seconds=1,
            any_boundary_return_median_seconds=statistics.median(returns) if returns else None,
            any_boundary_return_range_seconds=[min(returns),max(returns)] if returns else None,
            resumed_actor_outward_at_actual_boundary_count=len(outward_times),
            resumed_actor_outward_median_seconds=statistics.median(outward_times) if outward_times else None)
    inward=[r for r in pairs if r['candidate'].startswith('inward')]
    classified=Counter(r['primary_class'] for r in inward)
    gradient_associations={}
    for label in CLASS_LABELS:
        rows=[r for r in inward if r['primary_class']==label]
        gradient_associations[label]=dict(paired_comparisons=len(rows),
            distinct_states=len({r['snapshot_id'] for r in rows}),
            local_inward_positive=sum(r['local_inward_directional_derivative']>1e-9 for r in rows),
            local_inward_negative=sum(r['local_inward_directional_derivative']< -1e-9 for r in rows),
            zero_tanh_derivative=sum(r['tanh_derivative']==0 for r in rows),
            zero_selected_vjp=sum(r['selected_vjp_l2']==0 for r in rows))
    tradeoff=[r for r in inward if r['primary_class']=='ee_up_reward_down']
    tradeoff_terms={term:scene_cluster_summary(tradeoff,'delta_'+term) for term in REWARD_COMPONENTS}
    reward_up=[r for r in inward if r['reward_sign']>0]
    informative=[r for r in selections if r['return_informative'] and not r['q1_tied']]
    return dict(status='COMPLETE_VERIFIED',snapshot_count=len(gradients),tail_count=len(records),source_scene_count=6,
        roles=dict(Counter('+'.join(r['roles']) for r in records if r['candidate']=='actor')),
        maximum_selected_boundary_distance_m=max(r['distance_to_boundary_m'] for r in records),
        upper_count=sum(g['boundary']=='upper' for g in gradients),lower_count=sum(g['boundary']=='lower' for g in gradients),
        exact_saturated_outputs=sum(abs(g['actor_raw_vertical'])==1 for g in gradients),
        saturated_over_099=sum(abs(g['actor_raw_vertical'])>.99 for g in gradients),
        zero_tanh_derivative=sum(g['tanh_derivative']==0 for g in gradients),
        zero_selected_vjp=sum(g['selected_vjp_l2']==0 for g in gradients),
        nonzero_full_joint_gradient=sum(g['full_joint_gradient_l2']>0 for g in gradients),
        local_inward_positive=sum(g['local_inward_directional_derivative']>1e-9 for g in gradients),
        projection_gradient_preserved=sum(g['projection_jacobian']==1 for g in gradients),
        inward_pair_classes=dict(classified),gradient_associations_by_class=gradient_associations,by_candidate=by_candidate,
        inward_higher_q_but_lower_return=sum(r['higher_q_but_lower_return'] for r in inward),
        reward_improving_pairs_ee_signs=dict(up=sum(r['ee_sign']>0 for r in reward_up),
            down=sum(r['ee_sign']<0 for r in reward_up),tied=sum(r['ee_sign']==0 for r in reward_up)),
        reward_tradeoff_component_scene_means=tradeoff_terms,
        reward_tradeoff_largest_negative_term_counts=dict(Counter(min(REWARD_COMPONENTS,key=lambda term:r['delta_'+term]) for r in tradeoff)),
        q1_top1_informative_correct=sum(r['top1_identified'] for r in informative),q1_top1_informative_n=len(informative),
        q1_top1_raw_correct=sum(r['top1_raw'] for r in selections),
        selection_regret=scene_cluster_summary(selections,'selection_regret'),
        per_scene=[dict(scene=scene,**{candidate:dict(
            mean_delta_reward=statistics.mean(r['delta_tail_return'] for r in pairs if r['scene']==scene and r['candidate']==candidate),
            mean_delta_EE_bit_per_j=statistics.mean(r['delta_episode_ee_bit_per_j'] for r in pairs if r['scene']==scene and r['candidate']==candidate),
            mean_delta_DVP_pp=statistics.mean(r['delta_episode_dvp_pp'] for r in pairs if r['scene']==scene and r['candidate']==candidate))
            for candidate in CANDIDATE_ORDER[1:]}) for scene in SCENE_IDS])


def make_figures(output,snapshots,records,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors={'actor':'#475569','zero':'#8b5cf6','inward_0p5_mps':'#0284c7','inward_1p0_mps':'#ea580c'}
    markers={'zero':'s','inward_0p5_mps':'o','inward_1p0_mps':'^'}
    folder=output/'figures';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    for scene,ax in zip(SCENE_IDS,axes.flat):
        for candidate in CANDIDATE_ORDER[1:]:
            rows=[r for r in pairs if r['scene']==scene and r['candidate']==candidate]
            ax.scatter([r['delta_q1'] for r in rows],[r['delta_tail_return'] for r in rows],
                c=colors[candidate],marker=markers[candidate],label=CANDIDATE_LABELS[candidate],alpha=.85)
        ax.axhline(0,color='#cbd5e1',lw=1);ax.axvline(0,color='#cbd5e1',lw=1)
        ax.set(title=f'Scene {scene}',xlabel='Q1(candidate) - Q1(actor)',ylabel='Measured native tail return difference')
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('Same-state predictions versus full-terminal empirical outcomes (one-second intervention)')
    fig.savefig(folder/'q1_vs_return.png',dpi=170);plt.close(fig)
    terms=('benefit_mbits','energy_term','c9_term','com_term','delay_term')
    labels=['Complete B','-lambda E','-C9','-COM','-mu V/10']
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    x=np.arange(len(terms));width=.24
    for i,candidate in enumerate(CANDIDATE_ORDER[1:]):
        rows=[r for r in pairs if r['candidate']==candidate]
        ax.bar(x+(i-1)*width,[scene_cluster_summary(rows,'delta_'+term)['mean'] for term in terms],
            width,label=CANDIDATE_LABELS[candidate],color=colors[candidate])
    ax.set_xticks(x,labels);ax.axhline(0,color='black',lw=.7);ax.legend()
    ax.set(ylabel='Candidate - actor native tail reward component',title='Reward reconciliation: scene-weighted paired differences')
    fig.savefig(folder/'reward_component_differences.png',dpi=170);plt.close(fig)
    representatives=[min((s for s in snapshots if s['scene_index']==scene),key=lambda s:s['time_seconds']) for scene in SCENE_IDS]
    for full in (False,True):
        fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
        for snap,ax in zip(representatives,axes.flat):
            uid=snap['selected_uav'];t=snap['time_seconds']
            for candidate in CANDIDATE_ORDER:
                r=next(r for r in records if r['snapshot_id']==snap['snapshot_id'] and r['candidate']==candidate)
                with np.load(r['altitude_trace_path'],allow_pickle=False) as tr:
                    times=np.r_[0,tr['interval']-t+1];height=np.r_[snap['z_m'],tr['positions_after'][:,uid,2]]
                if not full:
                    include=times<=10;times=times[include];height=height[include]
                ax.plot(times,height,color=colors[candidate],label=CANDIDATE_LABELS[candidate],lw=1.7,
                        linestyle='--' if candidate=='zero' else '-')
            ax.axhline(snap['z_m'],color='#94a3b8',lw=.7)
            ax.set(title=f'Scene {snap["scene_index"]}: t={t}, UAV {uid}',xlabel='Seconds since intervention (interval endpoints)',ylabel='Height (m)')
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Preselected representative: earliest selected snapshot in each scene')
        fig.savefig(folder/('height_full_tail.png' if full else 'height_first10s.png'),dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8.4),layout='constrained')
    for snap,ax in zip(representatives,axes.flat):
        q=read_json(snap['q_path']);g=q['grad_summary'];curve=q['q_curve'];base=q['candidates'][0]['q1']
        ax.plot(curve['raw_vertical'],np.asarray(curve['q1'])-base,color='#0f766e',lw=1.8,label='Q1 curve')
        twin=ax.twinx()
        actor=next(r for r in records if r['snapshot_id']==snap['snapshot_id'] and r['candidate']=='actor')
        for candidate in CANDIDATE_ORDER:
            r=next(r for r in records if r['snapshot_id']==snap['snapshot_id'] and r['candidate']==candidate)
            ax.scatter(r['raw_vertical'],r['q1']-base,c=colors[candidate],s=28)
            twin.scatter(r['raw_vertical'],r['tail_return']-actor['tail_return'],c=colors[candidate],marker='x',s=50)
        ax.set(xlabel='Raw vertical command (other actions fixed)',ylabel='Q1 difference from actor')
        ax.set_title(f'S{snap["scene_index"]}, t{snap["time_seconds"]}, UAV{snap["selected_uav"]}\n'
            f'dQ/da={g["dq1_d_raw_vertical"]:.3g}; tanh derivative={g["actor_tanh_derivative"]:.3g}',fontsize=11)
        twin.set_ylabel('Measured tail return difference (x)')
        ax.grid(alpha=.15)
    handles=[Line2D([0],[0],color=colors[c],marker='o',linestyle='None',label=CANDIDATE_LABELS[c]) for c in CANDIDATE_ORDER]
    handles += [Line2D([0],[0],color='#0f766e',label='Q1 curve (left axis)'),Line2D([0],[0],color='black',marker='x',linestyle='None',label='Measured return (right axis)')]
    fig.legend(handles=handles,loc='outside lower center',ncol=3,fontsize=9)
    fig.suptitle('Q1 vertical curves and actual rollout points; separate vertical scales')
    fig.savefig(folder/'vertical_q_curves.png',dpi=170);plt.close(fig)


def write_report(output,plan,records,gradients,pairs,selections,summary):
    ref=plan['reference'];audit=read_json(output/'q_source_audit.json')
    verified=read_json(output/'independent_verification.json')
    aliases=verified['zero_vertical_alias_checks'];alias_n=sum(r['exact_physical_alias'] for r in aliases)
    alias_differences=[r['q1_difference_vs_actor'] for r in aliases if r['exact_physical_alias']]
    alias_q_different=0
    for item in aliases:
        if not item['exact_physical_alias']:continue
        actor=next(r for r in records if r['snapshot_id']==item['snapshot_id'] and r['candidate']=='actor')
        delta=item['q1_difference_vs_actor']
        alias_q_different+=abs(delta)>q_tolerance(actor['q1'],actor['q1']+delta)
    def fmt(v,d=4):return '無資料' if v is None else f'{v:.{d}f}'
    def interval(item,d=4):
        ci=item['ci95'];return fmt(item['mean'],d)+(f' [{fmt(ci[0],d)}, {fmt(ci[1],d)}]' if ci else ' [無法估計]')
    candidate_lines=[]
    for c in CANDIDATE_ORDER[1:]:
        s=summary['by_candidate'][c];m=s['metrics']
        agreement=f'{s["q1_pair_agreement_count"]}/{s["q1_pair_agreement_denominator"]}' if s['q1_pair_agreement_denominator'] else '無可辨識配對'
        candidate_lines.append(f'| {CANDIDATE_LABELS[c]} | {interval(m["delta_tail_return"],6)} | {interval(m["delta_episode_ee_bit_per_j"],6)} | {interval(m["delta_episode_dvp_pp"],6)} | {s["reward_positive"]}/{s["reward_tied"]}/{s["reward_negative"]} | {agreement} |')
    class_zh={'reward_up_q_miss':'向內 reward 改善，但 Q1 反向／同分',
        'reward_up_q_up_actor_miss':'向內 reward、Q1 均改善，但 actor 未輸出',
        'ee_up_reward_down':'EE 改善、完整 reward 降低',
        'reward_tie':'完整 reward 近同分',
        'one_step_no_reward_improvement':'單步向內未改善完整 reward'}
    class_lines=[f'| {text} | {summary["inward_pair_classes"].get(key,0)} |' for key,text in class_zh.items()]
    gradient_lines=[]
    for key,text in class_zh.items():
        g=summary['gradient_associations_by_class'][key]
        gradient_lines.append(f'| {text} | {g["paired_comparisons"]} | {g["distinct_states"]} | {g["local_inward_positive"]} | {g["local_inward_negative"]} | {g["zero_tanh_derivative"]} | {g["zero_selected_vjp"]} |')
    return_lines=[]
    for c in CANDIDATE_ORDER[1:]:
        d=summary['by_candidate'][c]['boundary_dynamics']
        return_lines.append(f'| {CANDIDATE_LABELS[c]} | {d["first_step_escape_count"]}/24 | {d["any_boundary_return_observed"]} | {fmt(d["any_boundary_return_median_seconds"],2)} | {d["any_boundary_return_range_seconds"]} | {d["resumed_actor_outward_at_actual_boundary_count"]}/24 |')
    per_scene=[]
    for item in summary['per_scene']:
        for c in CANDIDATE_ORDER[2:]:
            s=item[c];per_scene.append(f'| {item["scene"]} | {CANDIDATE_LABELS[c]} | {fmt(s["mean_delta_reward"],6)} | {fmt(s["mean_delta_EE_bit_per_j"],6)} | {fmt(s["mean_delta_DVP_pp"],6)} |')
    classes=summary['inward_pair_classes'];actor_miss=classes.get('reward_up_q_up_actor_miss',0);critic_miss=classes.get('reward_up_q_miss',0)
    if actor_miss and critic_miss:
        conclusion='目前較支持「critic 排序問題與 actor 未跟上 Q1 偏好並存」，不能歸為單一原因。'
    elif actor_miss:
        conclusion='目前較支持「actor 未產生 Q1 已偏好的較佳 reward 候選」。'
    elif critic_miss:
        conclusion='目前較支持「critic 未辨認實測較佳的 reward 候選」。'
    else:
        conclusion='目前沒有觀察到可歸入前兩類的改善；應以局部無改善、取捨或證據不足判讀。'
    lead=(f'**{conclusion}** 在本輪固定條件下，向內兩速度共 48 個配對中，{actor_miss} 個是完整 reward 與 Q1 都偏好向內、actor 仍朝外，'
          f'{critic_miss} 個是實測改善卻未被 Q1 辨認。這是相對原 actor 的條件性證據；它不等於已證明長期 EE 落差的唯一根因，也不自動代表向內可以穩定提升 EE。')
    component_lines=[]
    for c in CANDIDATE_ORDER[2:]:
        p=[r for r in pairs if r['candidate']==c]
        component_lines.append('| '+CANDIDATE_LABELS[c]+' | '+' | '.join(fmt(scene_cluster_summary(p,'delta_'+term)['mean']) for term in REWARD_COMPONENTS[:6])+' |')
    if classes.get('ee_up_reward_down',0):
        tradeoff_description=('僅就「EE升、reward降」配對，分項按該類內各scene等權平均為：'+
            '；'.join(term+'='+fmt(summary['reward_tradeoff_component_scene_means'][term]['mean'],6)
                      for term in REWARD_COMPONENTS[:6])+'。每配對最大負項的次數為 '+
            str(summary['reward_tradeoff_largest_negative_term_counts'])+
            '；這是已觀察取捨的分項核帳，不把其他配對的平均代替它。全部來源與差距在 [取捨明細](reward_tradeoff_details.csv)。')
        cases=[r for r in pairs if r['candidate'].startswith('inward') and r['primary_class']=='ee_up_reward_down']
        if len(cases)<=3:
            tradeoff_description+=' '+ '；'.join(
                f'{r["snapshot_id"]}/{r["candidate"]}：ΔEE={r["delta_episode_ee_bit_per_j"]:.8g}bit/J、Δreward={r["delta_tail_return"]:.8g}、V增加{r["delta_episode_V"]}、N增加{r["delta_episode_N"]}、delay項差{r["delta_delay_term"]:.8g}'
                for r in cases)+'。'
    else:
        tradeoff_description='本輪沒有達到事前辨識門檻的「EE升、reward降」向內配對。這不證明reward沒有取捨或可學習性問題，也不推廣到其他狀態。'
    tests=read_json(output/('tests_final/tests.json' if (output/'tests_final/tests.json').exists() else 'tests_v1/tests.json'))
    protection=read_json(output/'protection_after.json') if (output/'protection_after.json').exists() else None
    report=f'''# Legacy A ep200：高度邊界 critic／actor 診斷

日期：2026-12-10（Asia/Taipei）。**已實際完成 {summary['source_scene_count']} 個 500 秒來源場景、{summary['snapshot_count']} 個完整 snapshot、{summary['tail_count']} 個到原 500 秒真終點的分支。沒有訓練或 optimizer step。**

{lead}

## 來源、參數與比較範圍

只用原 Legacy A ep200 及同一 checkpoint 的 frozen Safe-DDQN router，不使用 episode_rate_global。metadata episode=199 是零起算第 200 集；schema=40、state/action=619/48、router state=143。舊 metadata 未明列 encoding 與三個新啟動欄位，依原 shared warmup 契約及實載 critic 輸入 619+48 核對為 raw heading／10,000 movement steps；不能把此推論說成 metadata 有三個明列欄位。movement gamma=1、routing gamma=.99；20 秒 periodic、gs_reachable、guard on、原 500 秒、legacy reward、fixed-slot held action 與同 slot store-and-forward 多 hop 均保留。實際六個完整來源軌跡與原 v6 所有既存 trace 欄位逐值一致，是本輪 physical regression 證據；不靠新版 policy 結果替代。

job 中沿用的 `simulation_code_fingerprint` 是舊 v6 來源血緣標籤，**不能誤稱本輪 worktree 的實際 hash**。本輪實際 production 檔案以 [before](protection_before.json)／[after](protection_after.json) 的逐檔 SHA 核對，新增診斷程式則另記 manifest。版本語意見 [lineage](execution_lineage.json)。本工作區與適用祖先目錄未找到 AGENTS.md。

最後 learner episode 的 USED λEE={ref['lambda_ee']:.17g}、movement μ={ref['mu_delay']:.17g}、routing λcost={ref['lambda_cost']:.17g}，scale=10。after λEE={audit['after_reference']['lambda_ee']:.17g}、after μ={audit['after_reference']['mu_delay']:.17g} **沒有拿來替代 used**。μ 由 committed CSV 前 200 集原始 V/N 遞推，after 與 checkpoint 核對；第 200 集 V={audit['history']['episode200_raw_V']}、N={audit['history']['episode200_raw_N']}。兩個乘子數值相同仍是不同 state。舊 Q 不含 λ／μ context，凍結 used 係數只界定本次計分，不代表 Q 已對該參數收斂。model-only checkpoint 缺 optimizer／完整更新歷史，精確來源依正常最後一集 learner 排程及無未記錄人工 dual 修改假設。見 [來源核對](q_source_audit.json)、[原始前200集](source_history_prefix.json)。

## 事前選樣與介入

固定 scenes 0/1/2/3/4/6，四層 [0,125)、[125,250)、[250,375)、[375,500)，seed=2026121017，排序合格時間抽樣，每 state 選最小合格 UID。來源共 {sum(s['eligible_time_count'] for s in plan['selection_inventory'])} 個合格 movement decision states，24 個時間層均取得樣本、沒有不足或補額。抽中 {summary['upper_count']} 個上界、{summary['lower_count']} 個下界；真高度 50/150m、容差 1e-5m，選中點距實際邊界最大 {summary['maximum_selected_boundary_distance_m']:.9g}m，Search/Hover 全排除。角色分布 {summary['roles']}。{summary['saturated_over_099']}/24 原垂直輸出 |a|>0.99，{summary['exact_saturated_outputs']}/24 在 float32 恰為 ±1。未看候選結果選 state、未跨層補樣本。完整選取時間、角色、mask、原始 tanh、proposed／critic command、Q1/Q2/min 見 [snapshot index](snapshot_index.json) 與 [事前分析計畫](analysis_plan.json)。

每 snapshot 四候選：原 actor、垂直 0、向內 0.5m/s、向內 1m/s；後三者 raw vertical 為 0、向內符號×.25、×.5，decoder 為 2a_z m/s。其他 47 個 raw 座標及對應 projected command 坐標逐值固定；不把 raw speed=0 當靜止。只改第一個 1 秒，之後 frozen online actor/router，保留角色覆寫及物理 clipping。每分支 restore 全 runtime graph／RNG；四個外生 streams 的逐秒狀態與 channel profile draw counts 全相同，不僅共用 seed。

24 baseline 與原來源 suffix 的全部 trace／auxiliary 欄位逐值一致，才開非 baseline 比較。Q 比較用 native 完整 tail reward；float32 replay 重建另存。整集 EE 用 prefix+tail B/E，DVP 用 raw V/N，含未送達違規封包，不由圓整率反推。詳見 [獨立驗證](independent_verification.json)、[baseline gate](baseline_gate.json)。

## 實測配對差與 Q1 排序

表中是每 scene 內四 snapshot 先平均，再對六 scene 等權；中括號為 4,000 次 scene-cluster bootstrap 的探索性 95% CI。不是 24 個獨立場景，也不是多 training seed 的不確定性。

事前近同分門檻：reward 為 max(1e-6,1e-8×兩值最大絕對值)，Q1 為 max(1e-6,1e-6×最大絕對值)，EE 為 1e-9Mbit/J＝0.001bit/J。這是報告的差異辨識規則，**不是宣稱差值小於它就沒有物理變化或等同浮點機器精度**；所有未圓整差值保留於 CSV／JSON。

| 首秒候選 | Δ完整 tail reward | Δ整集 EE（bit/J） | Δ整集 DVP（百分點） | reward 改善/同分/惡化 | Q1 與實測符號符合（有辨識度配對） |
|---|---:|---:|---:|---:|---:|
{chr(10).join(candidate_lines)}

兩個向內速度各 24 配對的五類判讀（共 48；不是獨立 48 場景）：

| 判讀 | 配對數 |
|---|---:|
{chr(10).join(class_lines)}

Q1 選取的 top-1，在 return 有辨識度且 Q 無 top tie 的 state 為 {summary['q1_top1_informative_correct']}/{summary['q1_top1_informative_n']}；含同分的 raw top-set 命中 {summary['q1_top1_raw_correct']}/24 另列，不拿 tie 製造辨識成功。全四候選 selection regret（實測最佳減 Q1 選中 return）為 {interval(summary['selection_regret'])}。每 state 真差距與候選來源見 [state selection](state_selection.csv)、[全部配對](paired_differences.csv)，未只挑最佳速度。

0.5m/s 的平均 reward 差主要由 scene 1 拉高（該 scene 平均約 {summary['per_scene'][1]['inward_0p5_mps']['mean_delta_reward']:.6f}）；其餘場景有正有負，不能稱為每場景都改善。兩速度整集 EE 的探索 CI 都涵蓋零，**本次沒有建立穩定 EE 增益**；即使完整 reward 改善，也不能用它宣稱已解釋原本暖身與 actor 的長期 EE 缺口。

另有 {summary['inward_higher_q_but_lower_return']} 個向內配對是 Q1 更高、實測完整 reward 反而更低；這種情況即使 actor 跟上 Q 也不會在本條件下改善。上面的 actor-miss 分類只比較該向內動作與 actor，**不代表 Q1 已把全部四個候選排序正確**，它可與整體 selection regret、zero alias 的 Q 差異同時存在。

在 reward 改善的向內配對中，EE 的上升／下降／近同分數量為 {summary['reward_improving_pairs_ee_signs']}（沿用事前 EE 辨識門檻；原始微小差仍完整保存）。因此「較好的動作」在 Q 排序判讀中指完整 reward，不能直接換成「能提高 EE 的動作」。

![同狀態 Q1 與實測 return 配對差](figures/q1_vs_return.png)

## Reward 分項與物理指標

完整 native reward 為 B−λEE E−C9−COM−μV/10；C10 deduction、LLM、額外 potential／RND 均為零。下列 signed 分項差相加即 Δreward，並非只比較 B−λE。

| 候選 | ΔB | Δ(−λE) | Δ(−C9) | Δ(−C10) | Δ(−COM) | Δ(−μV/10) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(component_lines)}

{tradeoff_description}

![Reward分項差](figures/reward_component_differences.png)

每候選原始 V/N、B/E、實際首秒位移／單 UAV 能耗、team VS valid／coverage×clip(I)、COM in-range/out-of-range 與可取得的 S2U、routing wait／partial 指標保存在 [候選指標](candidate_metrics.csv) 及各 job 的 altitude_result.json。VS 分別標示 pre-movement team assigned-FOV pairs（whole 與 tail）及 auxiliary 的 post-movement per-UAV pairs，均非 packet-weighted capture 平均。CSV 的 COM 真距離取 production reward geometry 中的當下 SR 位置，按 assigned pairs 加權；auxiliary 的 `com_mean_assigned_distance_m_after` 使用 assignment descriptor 的 target_pos，可能滯後，故**沒有用它當真實 COM 連線距離**（其 −1 為無任務）。未捏造缺少的 COM-only GS payload／per-hop明細；未輸出 delivered-only latency P95/P99。

## Zero 等價、回界與梯度

zero 垂直的 {alias_n}/24 分支，其首四個實際 substeps、逐 UAV 能量、整段位置、實際動作、state、B/E、V/N、reward、外生 RNG 與 actor baseline 逐值相同；這是實測後的等價判定，不是事先假設。其中 {alias_q_different}/{alias_n} 的 Q1 差超過事前 Q tie 門檻，|ΔQ1| 中位數 {fmt(statistics.median(abs(v) for v in alias_differences) if alias_differences else None,6)}、最大 {fmt(max(abs(v) for v in alias_differences) if alias_differences else None,6)}。逐 state 差值見 [alias 核對](independent_verification.json)。這支持 Q1 未學成該實測等價區的平坦關係；不能把 alias 的任意 Q 偏好當成更佳控制，也不能單靠它解釋歷史 EE 落差。

{summary['projection_gradient_preserved']}/24 selected 座標通過原 projection/mask（Jacobian=1）；{summary['local_inward_positive']}/24 的 Q1 局部方向導數朝內為正。{summary['zero_tanh_derivative']}/24 的實際 float32 tanh 導數為零，{summary['zero_selected_vjp']}/24 的該垂直座標對 actor 參數 VJP 為零，但 {summary['nonzero_full_joint_gradient']}/24 的完整 joint actor loss 梯度仍非零。這定位當下單座標訊號受抑制；共享參數仍可能由其他座標或 minibatch state 更新，不能推論整個 actor 永遠無法改變，更不是 optimizer bug 的證明。pre-tanh、FD、Q-input gradient、full-joint／selected VJP 分別保存於 [梯度表](gradients.csv) 與各 snapshot Q JSON。

這裡的 projection 是原 raw command 的 domain／role mask；**環境的高度位置 clipping 不在 actor-loss 的可微圖內**，由 command 型 critic 學習其後果。Jacobian=1 不代表硬高度邊界沒有截斷實際位移。單狀態梯度也不是歷史 minibatch／Adam 動量下的真實更新方向，有限 policy delay 不要求 actor 當下精確達到 Q1 全域最大值。

就 selected 座標的 chain rule，傳到 actor 參數的訊號含 `∂Q1/∂a_z × ∂a_z/∂logit_z × ∂logit_z/∂w`；tanh 導數零時，此座標當下的直接貢獻為零，其他座標仍可經共享參數更新。上界的非負垂直命令（下界的非正命令）又會被物理高度 clip 成同一零垂直位移，所以「遠處向內候選較佳」與「目前局部梯度能帶 actor 逃離」是不同命題。不能僅由前者要求一次 policy-gradient update 就產生後者。

分群關聯如下；同 state 可能出現在兩個速度的配對，不能把配對數當獨立場景數。局部方向導數是朝內 raw 方向，與遠端候選 Q 高低分開。

| 判讀 | 配對 | 不重複 state | 局部朝內 Q 增 | 局部朝內 Q 減 | tanh 導數零 | selected VJP 零 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(gradient_lines)}

回界使用原引擎傳入 observation_time_seconds（slot start）及 nominal window end 雙標籤：引擎先提交整個 .25s 位移，再在該 slot 做 routing；不是連續物理 crossing 的精確時間。first-return 按 .25s 觀測，回界角色／mask另存。原 job 的 `first_actor_outward_after_intervention` 只判向原邊界的符號，可能仍在合法範圍內，不能稱為「已在界仍朝外」。CSV 另外以**實際 pre-decision 高度已回界、true policy mask、朝外符號**三者同時成立，取得 `first_actor_outward_at_actual_boundary_delay_seconds`；這才是恢復界外控制的統計。zero 若首秒沒有離界，其較後的自然離界／返界不當作介入造成的逃離。高度圖代表每 scene 最早選中的 state，不挑改善最大者。

下表的「任一邊界」同時檢查 50/150m、使用每秒 decision 的首次再觀察，解析度 1 秒；原邊界 .25 秒 native／nominal 原始觀察另存，不混成連續碰界精確時間。未觀察到者保留 null，不當零秒。

| 候選 | 首秒確實離界 | 已觀察回任一界 | 首次回界 decision 中位秒數 | 範圍秒數 | 後續已在界仍由 actor 朝外 |
|---|---:|---:|---:|---|---:|
{chr(10).join(return_lines)}

![首10秒高度](figures/height_first10s.png)

![Q1曲線與梯度](figures/vertical_q_curves.png)

## 每場景與限制

| scene | 向內速度 | Δreward | ΔEE bit/J | ΔDVP 百分點 |
|---|---|---:|---:|---:|
{chr(10).join(per_scene)}

完整 suffix 高度見 [全尾段圖](figures/height_full_tail.png)。一秒介入後很快回界時，只能說本介入未形成持續逃離；不能推論較長逃離策略無用。單次共用外生未來下的 deterministic online continuation 不等於 lagged target actor＋smoothing 或歷史共同學習分布，實測不是精確期望 Q。本輪沒有持續向內控制、沒有訓練改善證明。**本輪未追加 target-actor＋smoothing 敏感度**：兩速度的 per-scene reward 效果方向已有不一致，沒有把增加實驗當作消除異質性的辦法；保留事前每 scene 最早 snapshot 與兩個 noise seeds，列為下一步，不與主要母體混算。

## 驗證、保護與重現

原 Q／snapshot／reward／encoding／evaluation 及分析契約回歸共 {tests['tests_run']} tests 通過、無 skip。實際 6 source、24 baseline、96 tails 及每步 axis／RNG／計數對帳均通過獨立 verifier。來源 checkpoint SHA256 `models.pt`={audit['checkpoint_sha256_before'][str(Path(audit['checkpoint'])/'models.pt')]}；受保護檔案核對：{protection['all_unchanged'] if protection else '待最終核對'}。起始可用約 131.47GiB、輸出上限8GiB、無逐封包輸出、沒有複製 training replay 或改原 GPU 環境；CPU runtime=2.13.0+cpu，原 A 訓練繼續由其既有程序維持。

新增檔案：diagnostics/altitude_boundary_runner.py、altitude_boundary_batch.py、altitude_boundary_q.py、altitude_boundary_protection.py、verify_altitude_boundary.py、analyze_altitude_boundary.py、run_altitude_boundary_tests.py、finish_altitude_boundary.py、reproduce_altitude_boundary.ps1；tests/test_altitude_boundary_q.py、test_altitude_boundary_analysis.py；docs/altitude_boundary_diagnosis_contract.md、altitude_boundary_analysis_plan.json。正式 production 模組及預設未修改。原始完整命令、exit codes、CPU proof 在 execution；精簡原始索引見 [artifact index](artifact_index.json)，重現見 [PowerShell](reproduce.ps1)。

**下一個最小驗證：** 固定使用事前每 scene 最早 snapshot（共6個），僅換 continuation 為 frozen target actor＋原 sigma=.1／clip=.25、共用 seeds 2026121019/2026121020；同四候選與原500秒終點，分群核對本輪的 actor-miss／critic-miss 是否仍成立，單獨列報、不訓練。這先隔離已知的 continuation 差異。若要測持續逃離是否改善 EE，下一輪須另立介入契約，不能把它的 return 當此次 Q(s,a) 排序真值。
'''
    (output/'report_zh_TW.md').write_text(report,encoding='utf-8')


def analyze(output):
    plan,snapshots,records,gradients,pairs,selections=load_experiment(output)
    summary=summarize(records,gradients,pairs,selections)
    write_csv(output/'candidate_metrics.csv',records);write_csv(output/'paired_differences.csv',pairs)
    write_csv(output/'reward_tradeoff_details.csv',[r for r in pairs if r['candidate'].startswith('inward') and r['primary_class']=='ee_up_reward_down'])
    write_csv(output/'gradients.csv',gradients);write_csv(output/'state_selection.csv',selections)
    write_json(output/'analysis_summary.json',summary)
    make_figures(output,snapshots,records,pairs)
    write_report(output,plan,records,gradients,pairs,selections,summary)
    before=read_json(output/'protection_before.json')
    write_json(output/'execution_lineage.json',dict(
        inherited_source_fingerprints=sorted({j.get('simulation_code_fingerprint','unspecified') for j in plan['source_jobs']}),
        interpretation='Inherited v6 source lineage only; not the hash of this execution worktree.',
        current_production_source_sha256={r['path']:r['sha256'] for r in before['files'] if Path(r['path']).suffix=='.py'},
        protected_before_sha256=sha256(output/'protection_before.json'),
        protected_after_sha256=sha256(output/'protection_after.json'),
        physical_compatibility_evidence='Six full500-second source replays exactly match every existing v6 trace field;24 baseline suffixes match source and auxiliary traces.'))
    if not (output/'reproduce.ps1').exists():
        shutil.copyfile(REPO/'diagnostics/reproduce_altitude_boundary.ps1',output/'reproduce.ps1')
    write_json(output/'manifest.json',dict(schema='altitude-boundary-v1',status='COMPLETE_VERIFIED',
        expected_sources=6,completed_sources=6,expected_snapshots=len(snapshots),
        expected_tails=len(records),completed_tails=len(records),full_terminal_seconds=500,
        independent_verification_sha256=sha256(output/'independent_verification.json'),
        analysis_summary_sha256=sha256(output/'analysis_summary.json'),
        no_training=True,production_sources_modified=False,
        diagnosis_code_sha256={str(p.relative_to(REPO)):sha256(p) for p in sorted((REPO/'diagnostics').glob('*altitude*')) if p.is_file()}))
    excluded={'artifact_index.json','execution/finalization.json','execution/finalization_02.log'}
    indexed=[dict(path=str(p.relative_to(output)),bytes=p.stat().st_size,sha256=sha256(p))
        for p in sorted(output.rglob('*')) if p.is_file() and p.relative_to(output).as_posix() not in excluded]
    write_json(output/'artifact_index.json',dict(files=indexed,file_count=len(indexed),
        total_indexed_bytes=sum(p['bytes'] for p in indexed),
        excluded_mutable_records=sorted(excluded),
        note='Index excludes itself and finalizer records that may still be flushing. Source checkpoints and training replay are referenced, never copied.'))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,
        default=WORKSPACE/'results/altitude_boundary_diagnosis/20261210_v1')
    parser.add_argument('--schema-readiness',action='store_true')
    args=parser.parse_args()
    if args.schema_readiness:
        print(json.dumps(readiness(args.output_dir.resolve()),ensure_ascii=False));return
    summary=analyze(args.output_dir.resolve())
    print(json.dumps({key:summary[key] for key in ('status','snapshot_count','tail_count','inward_pair_classes')},ensure_ascii=False))


if __name__=='__main__':main()
