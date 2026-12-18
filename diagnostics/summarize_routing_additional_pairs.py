"""Read-only paired statistics for general and deliberately urgent routing data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from diagnostics.calibrate_episode_rate_global import calibrate_layer,CANDIDATE_SCHEMA


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def tail_components(directory,intervention_slot):
    value=read(Path(directory)/'slot_summaries.json');rows=value['rows']
    if not rows or rows[-1]['slot']!=1999 or rows[-1]['end']!=500.:
        raise ValueError('full observed tail must end at the original500s terminal')
    slots=[r for r in rows if int(r['slot'])>=int(intervention_slot)]
    if not slots or slots[0]['slot']!=int(intervention_slot):raise ValueError('intervention slot absent from reference/alternative')
    prefix=value['prefix'];last_V,last_N=int(prefix['V']),int(prefix['N'])
    costs=[];costs_after=[]
    for index,row in enumerate(rows):
        if int(row['slot'])!=int(rows[0]['slot'])+index or row['start']!=int(row['slot'])*.25 or row['end']!=int(row['slot'])*.25+.25:
            raise ValueError('slot summary has missing, repeated, or misaligned time windows')
        V,N=int(row['V']),int(row['N']);before=last_V/last_N if last_N else 0.;after=V/N if N else 0.
        if (V-last_V,N-last_N)!=(int(row['v']),int(row['n'])) or not 0<=V<=N:
            raise ValueError('raw slot V/N increments do not conserve cumulative counts')
        terminal_adjustment=.05 if int(row['slot'])==1999 and N else 0.
        cost=after-before-terminal_adjustment;costs.append(cost)
        if row['slot']>=int(intervention_slot):costs_after.append(cost)
        last_V,last_N=V,N
    return dict(F_tail=math.fsum(float(r['F']) for r in slots),B_tail=math.fsum(float(r['B']) for r in slots),
        first_slot=slots[0]['slot'],last_slot=slots[-1]['slot'],observed_cost_tail=math.fsum(costs_after),
        observed_cost_from50=math.fsum(costs),V=last_V,N=last_N,
        D=last_V/last_N if last_N else None,slot_rows=slots)


def candidate_records(item,result,reference_tail,alternative_tail,scene_id):
    """The common t50-to-intervention prefix cancels; use the actual action tail."""
    records=[];uid=str(item['candidate']['uid']);continuation=hashlib.sha256(json.dumps(
        {key:item['base_job'][key] for key in ['movement_checkpoint','routing_checkpoint','reference','continuation_policy']},sort_keys=True).encode()).hexdigest()
    for name,tail,action in [('reference',reference_tail,result['reference_action']),('alternative_1',alternative_tail,result['alternative_action'])]:
        records.append(dict(schema=CANDIDATE_SCHEMA,layer='routing',group=item['group'],source_scene_index=item['source_scene_index'],
            source_scene_id=scene_id,snapshot_id=item['pair_id'],candidate_id=name,reference_candidate_id='reference',
            continuation_id=continuation,reference_parameters=item['base_job']['reference'],F_tail_non_delay=tail['F_tail'],
            whole_episode_violated_packets=tail['V'],whole_episode_eligible_packets=tail['N'],horizon_seconds=500,terminal=True,
            first_action_only_changed=True,same_state_verified=True,policy_updates=0,action_semantics='routing_choice',first_action={uid:int(action)},
            intervention_slot=int(item['candidate']['slot_index']),restored_source_snapshot_seconds=50.,
            implicit_same_state_verified_by_census_hash=True,routing_policy_gamma=.99,return_aggregation_gamma=1.,
            selection_stratum=item['stratum'],selection_basis=item['selection_basis']))
    return records


def calibrate_strata(records_by_stratum,expected,completed,*,seed=2026120904,replicates=4096):
    layers={};draws=[]
    for stratum in ['general','targeted']:
        result,pairs,bootstrap=calibrate_layer(records_by_stratum.get(stratum,[]),'routing',seed=seed,replicates=replicates)
        result.update(selection_stratum=stratum,planned_pairs=expected.get(stratum,0),completed_pairs=completed.get(stratum,0),
            all_zero_pairs_retained=True,population=('HOL and >=2 legal positive-envelope alternatives in the [50,500) reference window'
                if stratum=='general' else 'deliberate strict-bound or heuristic urgency subset, not representative of general TRAIN'),
            record_source='verified additional full500s branches, original calibration unchanged')
        if completed.get(stratum,0)!=expected.get(stratum,0):
            result['status']='PENDING';result['K']=None;result['reasons'].append('planned stratum not completely executed; no interim calibration')
            for key in ('multiplier_initial','multiplier_eta','eta','effective_alpha_initial','effective_eta'):result[key]=None
        layers[stratum]=result;draws.extend(dict(selection_stratum=stratum,**d) for d in bootstrap)
    return layers,draws


def summarize(plan_path,output,*,seed=2026120904,replicates=4096):
    plan_path,output=Path(plan_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('use a new independent summary directory')
    plan=read(plan_path);manifest=read(plan_path.parent/'manifest.json')
    if len(plan['pairs'])>12:raise ValueError('additional pair budget exceeded')
    states={r['pair_id']:r for r in manifest['pairs']};hashes={str(plan_path):sha(plan_path),str(plan_path.parent/'manifest.json'):sha(plan_path.parent/'manifest.json')}
    expected={s:sum(p['stratum']==s for p in plan['pairs']) for s in ['general','targeted']};completed={'general':0,'targeted':0}
    records={'general':[],'targeted':[]};statistics=[];pending=[]
    for item in plan['pairs']:
        root=Path(item['directory']);state=states.get(item['pair_id'],{})
        if state.get('status')!='COMPLETED':pending.append(item['pair_id']);continue
        external_path=root/'execution_evidence/process_result.json';stderr=root/'execution_evidence/stderr.log';proof_path=root/'runtime_proof.json';result_path=root/'pair_result.json'
        result,external,proof=read(result_path),read(external_path),read(proof_path)
        if external.get('exit_code')!=0 or stderr.read_bytes() or result.get('status')!='COMPLETED' or not result.get('terminal'):
            raise ValueError('incomplete/failed extra pair execution')
        if proof.get('torch_version')!='2.13.0+cpu' or proof.get('cuda_compiled') is not False:
            raise ValueError('isolated CPU proof missing')
        if result.get('training_updates')!=0 or not result.get('state_mask_prefix_hol_verified') or not result.get('external_rng_pair_exact'):
            raise ValueError('pair continuation/common-randomness contract failed')
        if result.get('current_mode')!='legacy' or result.get('routing_gamma')!=.99 or result.get('aggregation_gamma')!=1.:
            raise ValueError('source routing policy/return semantics changed')
        for source,digest in {**result['source_checkpoint_sha256'],**result['cached_reference_sha256']}.items():
            if sha(source)!=digest:raise ValueError('protected input changed: '+source)
        refdir=Path(item['reference_directory']);altdir=Path(result['alternative_directory']);slot=int(item['candidate']['slot_index'])
        reference,alternative=tail_components(refdir,slot),tail_components(altdir,slot)
        if (reference['V'],reference['N'])!=(result['base_V'],result['base_N']) or (alternative['V'],alternative['N'])!=(result['alternative_V'],result['alternative_N']):
            raise ValueError('raw slot cohorts do not conserve full-episode counts')
        scene_id=read(refdir/'result.json')['scenario_id'];records[item['stratum']].extend(candidate_records(item,result,reference,alternative,scene_id))
        completed[item['stratum']]+=1
        deltaF=alternative['F_tail']-reference['F_tail'];deltaD=alternative['D']-reference['D']
        if not math.isclose(deltaD,result['delta_D'],rel_tol=0,abs_tol=1e-14):raise ValueError('raw DVP difference disagrees')
        slot_F=[a['F']-r['F'] for r,a in zip(reference['slot_rows'],alternative['slot_rows'])]
        statistics.append(dict(pair_id=item['pair_id'],stratum=item['stratum'],selection_basis=item['selection_basis'],group=item['group'],scene=item['source_scene_index'],
            intervention_seconds=float(item['candidate']['time_seconds']),true_terminal_seconds=500.,reference_action=result['reference_action'],alternative_action=result['alternative_action'],
            current_hol_overdue=not item['candidate']['hol']['decision_not_overdue'],
            delta_F_alt_minus_ref=deltaF,delta_F_source50_cumulative=result['delta_F'],delta_V=result['delta_V'],delta_N=result['delta_N'],delta_D_alt_minus_ref=deltaD,
            slot_F_positive_delta=math.fsum(max(x,0.) for x in slot_F),slot_F_negative_delta=math.fsum(min(x,0.) for x in slot_F),
            global_cost_tail_delta=alternative['observed_cost_tail']-reference['observed_cost_tail'],
            matched_packet_results=result['comparison']['terminal_packet_comparison'],
            baseline_slot_service_available=result.get('baseline_selected_slot_link_service') is not None))
        for path in [external_path,stderr,proof_path,result_path,refdir/'slot_summaries.json',altdir/'slot_summaries.json']:
            hashes[str(path)]=sha(path)
    layers,draws=calibrate_strata(records,expected,completed,seed=seed,replicates=replicates)
    result=dict(schema='routing-additional-pair-summary-v1',execution_status=manifest['status'],planned_pairs=len(plan['pairs']),completed_pairs=len(statistics),pending_pairs=pending,
        selection_populations=layers,paired_statistics=statistics,ready_for_training=False,original_calibration_modified=False,
        readiness_semantics='This diagnostic reports conditional estimates only; it never changes any calibration readiness flag.',
        source_policy_mode='legacy frozen A/D router gamma .99 and deterministic movement actor',
        F_semantics='undiscounted sum of complete timely+late useful delivery /10000 from the actual intervention slot through500s',
        D_semantics='raw whole-episode V/N; signed global cost sum difference equals deltaD with identical prefix/terminal threshold',
        delta_sign='paired_statistics use alternative-reference; underlying unchanged calibrate_layer uses reference-alternative and absolute magnitudes',
        original_thresholds_preserved=dict(F_floor=1e-8,D_floor=1e-6,bootstrap_minimum_valid_fraction=.8,TRAIN_scenes=[0,3,6]),
        input_sha256=hashes,implementation_sha256={str(Path(__file__).resolve()):sha(__file__)},
        limitations=['The general sample is conditional on boundary HOL and alternative receivers, not all empty-queue future-service controls.',
            'Heuristic urgency is not proven high sensitivity; its K, if identified, is conditional and must not be pooled with general samples.',
            'Only TRAIN source scenes are used; preserved validation scenes are not selected or used for K.',
            'No optimizer updates, network changes, reward/deadline changes, or long training are performed by this summary.'])
    output.mkdir(parents=True);write(output/'summary.json',result)
    with (output/'paired_statistics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=[k for k in statistics[0] if k!='matched_packet_results'] if statistics else ['pair_id']
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows({k:v for k,v in row.items() if k!='matched_packet_results'} for row in statistics)
    with (output/'bootstrap_samples.jsonl').open('w',encoding='utf-8') as stream:
        for row in draws:stream.write(json.dumps(row,allow_nan=False)+'\n')
    for path,digest in hashes.items():
        if sha(path)!=digest:raise AssertionError('summary input changed during analysis')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=2026120904);parser.add_argument('--bootstrap-replicates',type=int,default=4096);args=parser.parse_args()
    result=summarize(args.plan,args.output_dir,seed=args.seed,replicates=args.bootstrap_replicates)
    print(json.dumps(dict(completed_pairs=result['completed_pairs'],planned_pairs=result['planned_pairs'],ready_for_training=False,
        population_scales={key:dict(status=value['status'],K=value['K']) for key,value in result['selection_populations'].items()})),flush=True)


if __name__=='__main__':main()
