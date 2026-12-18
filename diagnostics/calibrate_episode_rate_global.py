"""TRAIN-only, scene-balanced scale calibration; never train or modify a policy."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

SCHEMA='episode-rate-global-calibration-v1'
CANDIDATE_SCHEMA='episode-rate-calibration-candidate-v1'
TRAIN=(0,3,6);VALIDATION=(1,2,4)
MAX_INPUT_ROWS=10000


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def finite(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def movement_records(formal):
    formal=Path(formal).resolve();metadata=read(formal/'diagnosis_metadata.json');supplement=read(formal/'supplementary_summary.json')
    if metadata['execution_status']!='COMPLETED' or supplement['coverage_audit']['status']!='COMPLETE_VERIFIED_DESIGN':
        raise ValueError('requires the complete original movement diagnosis')
    rows=[json.loads(s) for s in (formal/'candidate_results.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(rows)!=240:raise ValueError('requires all 240 original own-routing movement branches')
    result=[]
    for r in rows:
        if r['snapshot_replay_verified'] is not True or r['snapshot_state_restored'] is not True or not all(r['evaluation_invariants'].values()):
            raise ValueError('movement candidate restore/freeze verification failed')
        terms=r['reward_terms']
        if not math.isclose(math.fsum(terms.values()),r['reward_sum'],rel_tol=1e-12,abs_tol=1e-7):raise ValueError('movement signed reward does not reconcile')
        result.append(dict(schema=CANDIDATE_SCHEMA,layer='movement',group=r['group'],source_scene_index=r['scenario_index'],
                           source_scene_id=r['scenario_id'],snapshot_id=r['snapshot_id'],candidate_id=r['candidate_id'],reference_candidate_id='actor',
                           continuation_id=r['group']+'_ep0200_own_used_router_frozen_online_actor',reference_parameters=r['reference'],
                           F_tail_non_delay=math.fsum(v for k,v in terms.items() if k!='delay_term'),
                           whole_episode_violated_packets=r['system_violated_packets'],whole_episode_eligible_packets=r['system_eligible_packets'],
                           horizon_seconds=500,terminal=r['terminal'],first_action_only_changed=True,same_state_verified=True,policy_updates=0,
                           action_semantics='movement_choice',first_action=r['critic_action'],result_path=str(Path(r['job_directory'])/'result.json')))
    return result


def route_paths(paths):
    if paths is None:return []
    return [Path(p).resolve() for p in (paths if isinstance(paths,(tuple,list)) else [paths])]


def load_route_records(paths):
    rows=[]
    for path in route_paths(paths):
        rows.extend(json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip())
    if len(rows)>MAX_INPUT_ROWS:raise ValueError('route calibration exceeds bounded row limit')
    return rows


def route_provenance(paths):
    """Accept collector outputs only after their complete external execution evidence exists."""
    audits=[];hashes={}
    for path in route_paths(paths):
        directory=path.parent;manifest_path=directory/'collection_manifest.json';plan_path=directory/'plan.json'
        if not manifest_path.exists() or not plan_path.exists():
            raise ValueError('route input needs its collection manifest/plan and external execution proof')
        manifest,plan=read(manifest_path),read(plan_path)
        if manifest.get('status')!='COMPLETED' or manifest.get('completed_pairs')!=len(plan['pairs']):
            raise ValueError('routing collection is not externally completed')
        hashes.update({str(p):sha(p) for p in (path,manifest_path,plan_path)})
        expected=[]
        for pair in plan['pairs']:
            root=Path(pair['directory']);result_path=root/'pair_result.json';proof_path=root/'runtime_proof.json'
            external_path=root/'execution_evidence/process_result.json';stderr_path=root/'execution_evidence/stderr.log'
            result,external,proof=read(result_path),read(external_path),read(proof_path)
            if result.get('status')!='COMPLETED' or external.get('exit_code')!=0 or stderr_path.read_bytes():
                raise ValueError('routing child failed/has stderr or incomplete result')
            if not result.get('baseline_replay_exact') or not result.get('external_rng_pair_exact'):
                raise ValueError('routing baseline/exogenous replay was not verified')
            if result.get('torch_version')!='2.13.0+cpu' or proof.get('torch_version')!='2.13.0+cpu' or proof.get('cuda_compiled') is not False or proof.get('torch_version_cuda') is not None:
                raise ValueError('routing child did not use verified CPU runtime')
            if Path(proof['path']).resolve()!=Path(plan['runtime']).resolve():raise ValueError('routing runtime differs from plan')
            program=proof.get('program',[])
            if '--pair-id' not in program or program[program.index('--pair-id')+1]!=pair['pair_id']:
                raise ValueError('routing runtime proof is for a different pair')
            if plan['schema'].endswith('v2') and not all(r.get('reference_service_verified') is True for r in result['records']):
                raise ValueError('routing candidate lacked real reference packet service')
            for checkpoint,digest in result['source_checkpoint_sha256'].items():
                if sha(checkpoint)!=digest:raise ValueError('source routing/movement checkpoint changed')
            expected.extend(result['records'])
            hashes.update({str(p):sha(p) for p in (result_path,proof_path,external_path,stderr_path)})
        actual=load_route_records(path)
        canonical=lambda rows:sorted(json.dumps(r,sort_keys=True,allow_nan=False) for r in rows)
        if canonical(actual)!=canonical(expected):raise ValueError('route JSONL does not match completed pair evidence')
        audits.append(dict(path=str(path),status='EXTERNAL_EXIT_AND_REPLAY_VERIFIED',pairs=len(plan['pairs']),collection_schema=plan['schema']))
    return audits,hashes


def paired_differences(rows,layer):
    """Reference-vs-each-alternative, never cross-state or cross-policy pairing."""
    if len(rows)>MAX_INPUT_ROWS:raise ValueError('bounded candidate row limit exceeded')
    groups=defaultdict(dict);scene_names={};scene_indices={}
    for r in rows:
        if r.get('schema')!=CANDIDATE_SCHEMA or r.get('layer')!=layer:raise ValueError('candidate schema/layer mismatch')
        if (r.get('horizon_seconds')!=500 or r.get('terminal') is not True or r.get('same_state_verified') is not True or
            r.get('first_action_only_changed') is not True or r.get('policy_updates')!=0):raise ValueError('candidate continuation/terminal contract failed')
        if r.get('action_semantics')!=layer+'_choice':raise ValueError('actual layer-specific actions required')
        action=r.get('first_action')
        if layer=='movement':
            flat=np.asarray(action)
            if flat.size!=48 or not np.issubdtype(flat.dtype,np.number) or not np.all(np.isfinite(flat)):
                raise ValueError('movement action must contain 48 finite original action values')
        elif not isinstance(action,dict) or len(action)!=1 or any(not str(k).isdigit() or not isinstance(v,int) or isinstance(v,bool) for k,v in action.items()):
            raise ValueError('routing calibration requires one actual sender/receiver action')
        scene_index=int(r['source_scene_index']);scene_name=str(r['source_scene_id'])
        if scene_index in scene_names and scene_names[scene_index]!=scene_name or scene_name in scene_indices and scene_indices[scene_name]!=scene_index:
            raise ValueError('source-scene identity/split alias mismatch')
        scene_names[scene_index]=scene_name;scene_indices[scene_name]=scene_index
        if not finite(r.get('F_tail_non_delay')):raise ValueError('nonfinite non-delay tail return')
        n,v=r.get('whole_episode_eligible_packets'),r.get('whole_episode_violated_packets')
        if not isinstance(n,int) or not isinstance(v,int) or isinstance(n,bool) or isinstance(v,bool) or not 0<=v<=n or n==0:
            raise ValueError('calibration requires raw integer V/N and final N>0')
        key=(str(r['group']),int(r['source_scene_index']),str(r['source_scene_id']),str(r['snapshot_id']))
        if r['candidate_id'] in groups[key]:raise ValueError('duplicate candidate identity')
        groups[key][r['candidate_id']]=r
    pairs=[]
    for (group,scene,scene_id,snapshot),candidates in sorted(groups.items()):
        reference_ids={r['reference_candidate_id'] for r in candidates.values()}
        if len(reference_ids)!=1:raise ValueError('ambiguous reference candidate')
        ref=candidates.get(next(iter(reference_ids)))
        if ref is None or len(candidates)<2:raise ValueError('missing reference or real alternative')
        actions=set()
        for cid,r in candidates.items():
            if r['continuation_id']!=ref['continuation_id'] or r['reference_parameters']!=ref['reference_parameters']:
                raise ValueError('same-snapshot continuation/reference differs')
            action=json.dumps(r['first_action'],sort_keys=True)
            if action in actions:raise ValueError('duplicate physical/command candidate action')
            actions.add(action)
            if cid==ref['candidate_id']:continue
            df=ref['F_tail_non_delay']-r['F_tail_non_delay']
            dd=ref['whole_episode_violated_packets']/ref['whole_episode_eligible_packets']-r['whole_episode_violated_packets']/r['whole_episode_eligible_packets']
            split='train' if scene in TRAIN else 'validation' if scene in VALIDATION else 'excluded'
            pairs.append(dict(layer=layer,group=group,source_scene_index=scene,source_scene_id=scene_id,snapshot_id=snapshot,
                              split=split,reference_candidate_id=ref['candidate_id'],candidate_id=cid,delta_F=df,delta_D=dd,
                              reference_D=ref['whole_episode_violated_packets']/ref['whole_episode_eligible_packets'],
                              candidate_D=r['whole_episode_violated_packets']/r['whole_episode_eligible_packets']))
    return pairs


def balanced_scales(pairs):
    """Median pairs per snapshot -> snapshots per group/scene -> groups per scene."""
    snapshots=defaultdict(list)
    for p in pairs:snapshots[p['source_scene_index'],p['group'],p['snapshot_id']].append(p)
    group_scenes=defaultdict(list);snapshot_rows=[]
    for (scene,group,snapshot),ps in sorted(snapshots.items()):
        f=float(np.median([abs(p['delta_F']) for p in ps]));d=float(np.median([abs(p['delta_D']) for p in ps]))
        ref=ps[0]['reference_D']
        snapshot_rows.append(dict(source_scene_index=scene,group=group,snapshot_id=snapshot,pairs=len(ps),F_scale=f,D_scale=d,reference_D=ref))
        group_scenes[scene,group].append((f,d,ref))
    scene_values=defaultdict(list);group_rows=[]
    for (scene,group),values in sorted(group_scenes.items()):
        f,d,ref=np.median(values,axis=0).tolist();scene_values[scene].append((f,d,ref))
        group_rows.append(dict(source_scene_index=scene,group=group,snapshots=len(values),F_scale=f,D_scale=d,reference_D=ref))
    scenes=[]
    for scene,values in sorted(scene_values.items()):
        f,d,ref=np.median(values,axis=0).tolist();scenes.append(dict(source_scene_index=scene,groups=len(values),F_scale=f,D_scale=d,reference_D=ref))
    f=float(np.median([r['F_scale'] for r in scenes])) if scenes else None
    d=float(np.median([r['D_scale'] for r in scenes])) if scenes else None
    return dict(F_scale=f,D_scale=d,scene_rows=scenes,group_scene_rows=group_rows,snapshot_rows=snapshot_rows)


def rescale_parameters(K,multiplier_initial,multiplier_eta,factor):
    if not all(finite(x) for x in (K,multiplier_initial,multiplier_eta,factor)) or K<=0 or factor<=0 or multiplier_initial<0 or multiplier_eta<=0:
        raise ValueError('invalid positive coordinate transformation')
    return dict(K=K*factor,multiplier_initial=multiplier_initial/factor,multiplier_eta=multiplier_eta/factor)


def calibrate_layer(rows,layer,*,seed=2026120904,replicates=4096,d_floor=1e-6,f_floor=1e-8,initial_fraction=.1,response_episodes=20):
    if not isinstance(replicates,int) or not 16<=replicates<=10000 or not all(finite(x) for x in (d_floor,f_floor,initial_fraction,response_episodes)) or d_floor<=0 or f_floor<=0 or initial_fraction<0 or response_episodes<=0:
        raise ValueError('invalid bounded calibration settings')
    pairs=paired_differences(rows,layer)
    train=[p for p in pairs if p['split']=='train'];validation=[p for p in pairs if p['split']=='validation']
    scales=balanced_scales(train);valid_scales=balanced_scales(validation)
    result=dict(status='INSUFFICIENT',layer=layer,K=None,multiplier_initial=None,multiplier_eta=None,eta=None,
                effective_alpha_initial=None,effective_eta=None,train_pair_count=len(train),validation_pair_count=len(validation),
                train_source_scene_count=len(scales['scene_rows']),train_scales=scales,
                thresholds=dict(abs_delta_D_floor=d_floor,abs_delta_F_floor=f_floor,minimum_train_source_scenes=3,minimum_train_pairs=3,minimum_valid_bootstrap_fraction=.8),
                distribution={split:dict(pairs=len(ps),zero_delta_D=sum(p['delta_D']==0 for p in ps),near_zero_delta_D=sum(abs(p['delta_D'])<=d_floor for p in ps),
                                        zero_delta_F=sum(p['delta_F']==0 for p in ps),near_zero_delta_F=sum(abs(p['delta_F'])<=f_floor for p in ps))
                              for split,ps in [('train',train),('validation',validation)]},reasons=[])
    train_groups={p['group'] for p in train}
    if any({p['source_scene_index'] for p in train if p['group']==g}!=set(TRAIN) for g in train_groups):
        result['reasons'].append('each observed TRAIN policy group must cover all three predeclared scenes')
    if {r['source_scene_index'] for r in scales['scene_rows']}!=set(TRAIN) or len(train)<3:
        result['reasons'].append('TRAIN needs all three predeclared source scenes and real candidate pairs')
    if scales['D_scale'] is None or scales['D_scale']<=d_floor:result['reasons'].append('median absolute TRAIN delta D is absent/near-zero; no epsilon substitution')
    if scales['F_scale'] is None or scales['F_scale']<=f_floor:result['reasons'].append('median absolute TRAIN delta F is absent/near-zero')
    draws=[];scene_rows=scales['scene_rows']
    if scene_rows:
        rng=np.random.default_rng(seed)
        for i,indices in enumerate(rng.integers(len(scene_rows),size=(replicates,len(scene_rows)))):
            f=float(np.median([scene_rows[j]['F_scale'] for j in indices]));d=float(np.median([scene_rows[j]['D_scale'] for j in indices]))
            k=f/d if f>f_floor and d>d_floor else None
            draws.append(dict(layer=layer,replicate=i,source_scene_indices=[scene_rows[j]['source_scene_index'] for j in indices],F_scale=f,D_scale=d,K=k))
    ks=[x['K'] for x in draws if x['K'] is not None];fraction=len(ks)/len(draws) if draws else 0.
    result['bootstrap']=dict(method='source-scene cluster resampling; all groups/snapshots/candidates kept together',seed=seed,replicates=len(draws),valid_fraction=fraction,
                             K_ci95=np.quantile(ks,[.025,.975]).tolist() if ks else None,scope='three TRAIN scenes, conditional on original policies/fading; starting-scale stability, not expected control improvement')
    if fraction<.8:result['reasons'].append('too many source-scene bootstrap samples have an unidentified scale')
    if not result['reasons']:
        K=scales['F_scale']/scales['D_scale']
        residual_reference=max(.05,float(np.median([abs(r['reference_D']-.05) for r in scene_rows])))
        effective_initial=initial_fraction*K;effective_eta=K/(response_episodes*residual_reference)
        result.update(status='CALIBRATED',K=K,multiplier_initial=effective_initial/K,multiplier_eta=effective_eta/K,eta=effective_eta/K,
                      effective_alpha_initial=effective_initial,effective_eta=effective_eta,
                      parameter_rationale=dict(initial_fraction=initial_fraction,response_episodes=response_episodes,reference_residual=residual_reference,
                                               rule=f'Initial effective coefficient is {100*initial_fraction:g}% of one median-balance unit; at TRAIN reference excess magnitude, response_episodes updates change effective alpha by one K. All chosen before validation, not copied from legacy.',
                                               units='alpha=K*multiplier; effective_eta=K*multiplier_eta; multiplier update uses D_episode-.05'))
    result['fixed_K_validation']=dict(K_from_train=result['K'],K_reselected=False,scales=valid_scales,
                                      median_penalty_to_nondelay_at_multiplier_one=result['K']*valid_scales['D_scale']/valid_scales['F_scale']
                                      if result['K'] is not None and valid_scales['F_scale'] is not None and valid_scales['F_scale']>f_floor else None)
    return result,pairs,draws


def run(formal,output,route_path=None,**settings):
    formal,output=Path(formal).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('calibration results are immutable; use a new output directory')
    movement=movement_records(formal);routing=load_route_records(route_path)
    hashes={str(formal/n):sha(formal/n) for n in ('candidate_results.jsonl','diagnosis_metadata.json','supplementary_summary.json')}
    route_audits,route_hashes=route_provenance(route_path);hashes.update(route_hashes)
    layers={};all_pairs=[];all_draws=[]
    for layer,records in [('movement',movement),('routing',routing)]:
        result,pairs,draws=calibrate_layer(records,layer,**settings);layers[layer]=result;all_pairs.extend(pairs);all_draws.extend(draws)
    output.mkdir(parents=True)
    payload=dict(schema=SCHEMA,layers=layers,ready_for_training=all(r['status']=='CALIBRATED' for r in layers.values()),
                 created_utc=datetime.now(timezone.utc).isoformat(),train_source_scene_indices=list(TRAIN),validation_source_scene_indices=list(VALIDATION),
                 estimator='median |delta| per snapshot, median snapshots per (group,scene), median groups per scene, median TRAIN scenes; K=F_scale/D_scale, not median per-pair ratio',
                 pair_orientation='reference minus each real same-snapshot alternative; absolute differences include zeros',
                 validation_selects_K=False,online_episode_N_used_to_set_K=False,input_sha256=hashes,route_execution_audits=route_audits,
                 implementation_sha256={str(Path(__file__).resolve()):sha(__file__)},candidate_schema=CANDIDATE_SCHEMA,
                 bounded_output=dict(maximum_input_rows_per_layer=MAX_INPUT_ROWS,maximum_bootstrap_replicates_per_layer=10000,packet_id_rows=0),
                 limitations=['Starting calibration only; no evidence that this improves EE/DVP or critic.',
                              'Movement uses A/D frozen own-used references, equal policy-family weighting; route is independently measured.',
                              'Parameters are proposed in effective-alpha coordinates, not inherited legacy numbers. Coordinate-only rescaling must preserve alpha and effective_eta.'])
    write(output/'calibration.json',payload)
    with (output/'pair_differences.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,sorted({k for r in all_pairs for k in r}));writer.writeheader();writer.writerows(all_pairs)
    with (output/'bootstrap_samples.jsonl').open('w',encoding='utf-8') as f:
        for r in all_draws:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    if any(sha(path)!=digest for path,digest in hashes.items()):raise AssertionError('calibration source input changed')
    return payload


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--movement-formal-dir',type=Path,required=True)
    parser.add_argument('--route-records',type=Path,nargs='+');parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--bootstrap-replicates',type=int,default=4096);parser.add_argument('--seed',type=int,default=2026120904)
    args=parser.parse_args(argv)
    result=run(args.movement_formal_dir,args.output_dir,args.route_records,seed=args.seed,replicates=args.bootstrap_replicates)
    print(json.dumps(dict(ready_for_training=result['ready_for_training'],layers={k:{n:v[n] for n in ('status','K','multiplier_initial','multiplier_eta')} for k,v in result['layers'].items()}),ensure_ascii=False))


if __name__=='__main__':main()
