"""Explicit, bounded exploratory scales; never certify sensitivity calibration.

The ordinary training CLI continues to require a calibrated artifact. Only the
standalone pilot entry may opt in to this predefined_experimental source.
"""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
from episode_rate_global import ROUTING_CONTROL_CONTRACT

PILOT_SCALE_SCHEMA = 'episode-rate-preselection-pilot-scale-v1'
PILOT_SOURCE = 'predefined_experimental'
MAX_PILOT_EPISODES = 40
MAX_PILOT_MOVEMENT_STEPS = 20000
TRAIN_SCENES = (0, 3, 6)
PILOT_PARAMETERS = dict(K_move=309.37682987481605, initial_mu=.1,
                        eta_move=.3159483684856975, initial_lambda=1., eta_route=.05)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def file_sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def build_predefined_pilot_scale(formal_dir, output_file, reference_root=None):
    """Freeze the equal-weight median of six whole-episode TRAIN returns.

    No validation outcomes, local nonzero candidates, or critic predictions are
    used. In gs_reachable, complete useful Mbit * 100 equals the routing return
    (complete useful bits /10000). The existing tail/prefix values are reconciled
    before that exact unit conversion is used for the complete episode.
    """
    formal=Path(formal_dir).resolve();output=Path(output_file).resolve()
    if output.exists():raise FileExistsError('pilot scale artifacts are immutable; choose a new path')
    workspace=Path(__file__).resolve().parent.parent
    refs=Path(reference_root).resolve() if reference_root is not None else workspace/'results/episode_rate_global'
    original_calibration=refs/'calibration_20261209_fixed6_service_v2/calibration.json'
    calibration=_read(original_calibration)
    if calibration['layers']['routing']['status']!='INSUFFICIENT' or calibration.get('ready_for_training') is not False:
        raise ValueError('this pilot keeps the original routing sensitivity calibration INSUFFICIENT')
    if (calibration.get('train_source_scene_indices') != list(TRAIN_SCENES)
            or set(TRAIN_SCENES) & set(calibration.get('validation_source_scene_indices', []))):
        raise ValueError('original calibration TRAIN/validation partition differs')
    hashes={str(original_calibration):file_sha256(original_calibration)}
    rows=[]
    candidate_plan=formal/'candidate_plan.json'
    hashes[str(candidate_plan)]=file_sha256(candidate_plan)
    candidates=_read(candidate_plan)
    for group in ('A','D'):
        collection=refs/f'route_candidates_20261209_train{group}_service_v2'
        plan_path=collection/'plan.json';manifest_path=collection/'collection_manifest.json'
        plan=_read(plan_path);manifest=_read(manifest_path)
        if manifest['status']!='COMPLETED':raise ValueError('fixed reference collection is incomplete')
        hashes.update({str(plan_path):file_sha256(plan_path),str(manifest_path):file_sha256(manifest_path)})
        for scene in TRAIN_SCENES:
            pairs=[p for p in plan['pairs'] if p['base_job']['group']==group and p['base_job']['scenario_index']==scene]
            if len(pairs)!=1:raise ValueError('requires exactly one fixed reference per TRAIN policy/scene')
            pair=pairs[0];job=pair['base_job'];directory=Path(pair['directory'])
            if job['episode_seconds']!=500 or job.get('continuation_policy','deterministic_actor')!='deterministic_actor':
                raise ValueError('fixed references must keep the original horizon and deterministic actor')
            if job.get('candidate_id')!='actor' or not any(c['group']==group and c['scenario_index']==scene and c['snapshot_id']==job['snapshot_id'] and c['candidate_id']=='actor' for c in candidates):
                raise ValueError('reference is not the predeclared original actor candidate')
            result_path=directory/'reference/result.json';pair_path=directory/'pair_result.json'
            result=_read(result_path);pair_result=_read(pair_path)
            records=pair_result['records'];record=next(r for r in records if r['candidate_id']=='reference')
            if pair_result['status']!='COMPLETED' or not pair_result['baseline_replay_exact'] or not pair_result['external_rng_pair_exact']:
                raise ValueError('reference replay/exogenous controls were not verified')
            if result['terminal'] is not True or result['start_interval']!=50 or not all(result['evaluation_invariants'].values()):
                raise ValueError('reference did not reach the real terminal with frozen learning')
            base=float(result['episode_B_mbit']);tail=float(result['B_mbit']);prefix=float(result['prefix_B_mbit'])
            f_tail=float(record['F_tail_non_delay'])
            if not all(math.isfinite(x) and x>=0 for x in (base,tail,prefix,f_tail)):
                raise ValueError('non-finite/negative complete-delivery reference')
            if not math.isclose(base,prefix+tail,rel_tol=1e-12,abs_tol=1e-8) or not math.isclose(f_tail,tail*100.,rel_tol=1e-12,abs_tol=1e-8):
                raise ValueError('whole/prefix/tail routing reward does not reconcile')
            full_return=base*100.
            for p in (result_path,pair_path):hashes[str(p)]=file_sha256(p)
            for p in pair['checkpoint_paths']:hashes[str(p)]=file_sha256(p)
            rows.append(dict(group=group,source_scene_index=scene,source_scene_id=result['scenario_id'],
                whole_episode_non_delay_routing_return=full_return,tail_non_delay_routing_return=f_tail,
                prefix_non_delay_return_from_complete_delivery=prefix*100.,complete_useful_mbit=base,
                reference_policy_id=result['policy_id'],reference_parameters=record['reference_parameters'],
                continuation_id=record['continuation_id'],horizon_seconds=500,source_mode='legacy',
                aggregation_gamma=1.,source_router_gamma=.99,
                result_path=str(result_path),source_checkpoint_paths=pair['checkpoint_paths']))
    values=[r['whole_episode_non_delay_routing_return'] for r in rows]
    f_ref=float(statistics.median(values))
    if len(rows)!=6 or not math.isfinite(f_ref) or f_ref<=0:
        raise ValueError('zero or insufficient F_ref; no epsilon fallback is permitted')
    payload=dict(schema=PILOT_SCALE_SCHEMA,source=PILOT_SOURCE,ready_for_training=False,
        candidate_sensitivity_calibration_status='INSUFFICIENT',routing_control_contract=ROUTING_CONTROL_CONTRACT,
        reference_rule='equal weight for six predeclared A/D x TRAIN scenes 0/3/6; median of whole 500s non-delay routing returns',
        F_ref=f_ref,K_route=f_ref,**PILOT_PARAMETERS,
        units=dict(routing_return='complete timely+late useful bits /10000, summed once per slot',
                   interpretation='lambda_cost=1: DVP delta .01 changes weighted cost by .01*F_ref',
                   effective_initial_routing_coefficient=f_ref,effective_routing_eta=.05*f_ref,
                   effective_initial_movement_coefficient=PILOT_PARAMETERS['K_move']*.1,
                   effective_movement_eta=PILOT_PARAMETERS['K_move']*PILOT_PARAMETERS['eta_move']),
        limits=dict(max_episodes=MAX_PILOT_EPISODES,max_movement_steps=MAX_PILOT_MOVEMENT_STEPS,
                    episode_seconds=500,training_seeds=1),
        train_scene_indices=list(TRAIN_SCENES),validation_used=False,reference_rows=rows,input_sha256=hashes,
        status='EXPLORATORY_STARTING_SCALE_NOT_SENSITIVITY_CALIBRATED',
        limitations=['This is a predefined experimental unit/starting scale, not an identified physical parameter or optimal weight.',
                     'References use the original fixed legacy A/D policies; restored new-mode physics is verified separately.',
                     'The original sensitivity calibration and long-training readiness remain unchanged.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return payload


def load_pilot_scale(path):
    path=Path(path).resolve();scale=_read(path)
    if scale.get('schema')!=PILOT_SCALE_SCHEMA or scale.get('source')!=PILOT_SOURCE:
        raise ValueError('requires the explicit predefined_experimental pilot scale schema')
    if scale.get('ready_for_training') is not False or scale.get('candidate_sensitivity_calibration_status')!='INSUFFICIENT':
        raise ValueError('exploratory scale must not relabel the sensitivity calibration as successful')
    if scale.get('routing_control_contract')!=ROUTING_CONTROL_CONTRACT or scale.get('validation_used') is not False:
        raise ValueError('pilot control contract or TRAIN-only scale provenance differs')
    for key,value in PILOT_PARAMETERS.items():
        if scale.get(key)!=value:raise ValueError('predeclared pilot starting parameters differ: '+key)
    values=[float(r['whole_episode_non_delay_routing_return']) for r in scale.get('reference_rows',[])]
    keys={(r['group'],int(r['source_scene_index'])) for r in scale.get('reference_rows',[])}
    if len(values)!=6 or keys!={(g,s) for g in ('A','D') for s in TRAIN_SCENES} or not all(math.isfinite(v) and v>=0 for v in values):
        raise ValueError('pilot needs all six predeclared TRAIN reference rows')
    f_ref=statistics.median(values)
    if f_ref<=0 or scale.get('F_ref')!=f_ref or scale.get('K_route')!=f_ref:
        raise ValueError('F_ref is zero or does not equal the fixed whole-episode median')
    if scale.get('limits')!=dict(max_episodes=40,max_movement_steps=20000,episode_seconds=500,training_seeds=1):
        raise ValueError('pilot limits cannot be extended silently')
    for name,digest in scale.get('input_sha256',{}).items():
        if file_sha256(name)!=digest:raise ValueError('pilot reference input changed: '+name)
    if not scale.get('input_sha256'):raise ValueError('pilot requires frozen reference input hashes')
    return scale


def pilot_training_overrides(scale_or_path,*,episodes,accept_predefined_experimental):
    if accept_predefined_experimental is not True:
        raise ValueError('explicit acceptance of predefined_experimental scales is required')
    if type(episodes) is not int or not 1<=episodes<=MAX_PILOT_EPISODES:
        raise ValueError('pilot has a hard limit of 40 complete 500-second episodes /20000 movement steps')
    if isinstance(scale_or_path,(str,Path)):
        path=Path(scale_or_path).resolve();scale=load_pilot_scale(path);artifact_hash=file_sha256(path)
    else:
        raise TypeError('pilot training requires the immutable scale artifact path, not an unverified dict')
    return dict(delay_constraint_mode='episode_rate_global',episode_rate_K_move=scale['K_move'],
        episode_rate_K_route=scale['K_route'],episode_rate_eta_move=scale['eta_move'],episode_rate_eta_route=scale['eta_route'],
        episode_rate_initial_mu=scale['initial_mu'],episode_rate_initial_lambda=scale['initial_lambda'],
        episode_rate_scale_source=PILOT_SOURCE,episode_rate_scale_artifact_sha256=artifact_hash,
        episode_rate_pilot_max_episodes=MAX_PILOT_EPISODES)


def validate_pilot_training_config(config,scale_path,*,accept_predefined_experimental):
    values=asdict(config) if is_dataclass(config) else dict(config)
    episodes=values['total_episodes']
    expected=pilot_training_overrides(scale_path,episodes=episodes,accept_predefined_experimental=accept_predefined_experimental)
    for key,value in expected.items():
        if values.get(key)!=value:raise ValueError('pilot TrainingConfig differs from accepted scale artifact: '+key)
    timing=dict(movement_critic_start_steps=2000,movement_actor_start_steps=10000,movement_behavior_start_steps=10000)
    fixed=dict(episode_seconds=500,routing_slot_seconds=.25,warmup_joint_transitions=10000,
               movement_critic_action_encoding='sin_cos',task_reassignment_trigger_mode='new_roi_periodic',
               task_reassignment_interval_seconds=20,routing_mode='gs_reachable',**timing)
    for key,value in fixed.items():
        if values.get(key)!=value:raise ValueError('pilot must retain formal D settings: '+key)
    if episodes*500>MAX_PILOT_MOVEMENT_STEPS:raise ValueError('pilot movement-step budget exceeded')
    return expected
