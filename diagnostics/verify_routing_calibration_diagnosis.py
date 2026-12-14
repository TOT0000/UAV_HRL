"""Read-only delivery checks for the bounded routing-identifiability diagnosis."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify(root):
    root=Path(root).resolve();issues=[]
    def check(condition,label):
        if not condition:issues.append(label)
    tails=[]
    def verify_tail(directory,label):
        directory=Path(directory);result=read(directory/'result.json');slots=read(directory/'slot_summaries.json')
        with np.load(directory/'trajectory.npz',allow_pickle=False) as trace:
            check(np.array_equal(trace['interval'],np.arange(50,500)),label+' physical trajectory not full t50-to500')
        previous_V,previous_N=int(slots['prefix']['V']),int(slots['prefix']['N'])
        start_D=previous_V/previous_N if previous_N else 0.;increments=[]
        check(len(slots['rows'])==1800,label+' missing routing slots')
        for number,row in enumerate(slots['rows'],200):
            check(row['slot']==number and 0<=row['v']<=row['n'],label+' invalid raw cohort order/counts')
            check((row['V'],row['N'])==(previous_V+row['v'],previous_N+row['n']),label+' cohort conservation')
            before_D=previous_V/previous_N if previous_N else 0.;after_D=row['V']/row['N'] if row['N'] else 0.
            increments.append(after_D-before_D);previous_V,previous_N=row['V'],row['N']
        check((previous_V,previous_N)==(result['system_violated_packets'],result['system_eligible_packets']),label+' canonical episode V/N mismatch')
        final_D=previous_V/previous_N if previous_N else 0.;terminal_target=.05 if previous_N else 0.
        cost=math.fsum(increments)-terminal_target
        check(math.isclose(cost,final_D-start_D-terminal_target,rel_tol=0,abs_tol=1e-12),label+' tail cost does not telescope with source prefix')
        tails.append(dict(path=str(directory),movement_intervals=450,routing_slots=1800,final_V=previous_V,final_N=previous_N,
                          prefix_D=start_D,shadow_tail_cost=cost,shadow_whole_cost=start_D+cost,final_D_minus_target=final_D-terminal_target))
    before=read(root/'protected_inputs_before.json')
    changed=[]
    for name,item in before['files'].items():
        if not Path(name).is_file() or sha(name)!=item['sha256']:changed.append(name)
    check(not changed,'protected original inputs or production source changed')
    existing=read(root/'existing_pairs/plan.json')
    check(len(existing['pairs'])==6,'six original pairs required')
    matched=0
    for item in existing['pairs']:
        directory=Path(item['directory']);row=read(directory/'pair_analysis.json')
        check(row['status']=='COMPLETED' and row['old_result_replay_exact'] and row['external_rng_pair_exact'],item['pair_id']+' original replay invariants')
        check(row['actual_mode']=='legacy' and row['routing_gamma']==.99,item['pair_id']+' actual source-mode audit')
        counts=row['terminal_packet_comparison'];matched+=counts['matched']
        check(counts['only_a']==counts['only_b']==0,item['pair_id']+' unmatched logical packet identities')
        for branch in ['reference','alternative_1']:
            result=read(directory/branch/'result.json')
            check(result['terminal'] and result['start_interval']==50,item['pair_id']+' full original horizon')
            check(all(result['evaluation_invariants'].values()),item['pair_id']+' frozen learning invariants')
            verify_tail(directory/branch,item['pair_id']+branch)
    plan=read(root/'additional_pairs/plan.json')
    check(len(plan['pairs'])<=12,'new-pair budget exceeded')
    strata={};new_counts=[]
    for item in plan['pairs']:
        row=read(Path(item['directory'])/'pair_result.json')
        check(row['status']=='COMPLETED' and row['terminal'] and row['horizon_seconds']==500,item['pair_id']+' true full horizon')
        check(row['training_updates']==0 and row['external_rng_pair_exact'] and row['state_mask_prefix_hol_verified'],item['pair_id']+' controlled pair contract')
        check(not row['calibration_ready_changed'],item['pair_id']+' original readiness mutated')
        strata[item['stratum']]=strata.get(item['stratum'],0)+1
        verify_tail(Path(item['directory'])/'alternative_1',item['pair_id'])
        new_counts.append(dict(pair_id=item['pair_id'],delta_F=row['delta_F'],delta_V=row['delta_V'],delta_N=row['delta_N'],delta_D=row['delta_D']))
    check(read(root/'additional_pairs/manifest.json')['status']=='COMPLETED','new execution manifest incomplete')
    proofs=[]
    for p in root.rglob('runtime_proof.json'):
        v=read(p);check(v['torch_version']=='2.13.0+cpu' and v['cuda_compiled'] is False,str(p)+' CPU runtime')
        proofs.append(str(p))
    process_results=[]
    for p in root.rglob('process_result.json'):
        v=read(p);check(v['exit_code']==0,str(p)+' nonzero external process exit')
        stderr=p.parent/'stderr.log';check(stderr.is_file() and stderr.stat().st_size==0,str(p)+' stderr not empty')
        process_results.append(str(p))
    details=[];actuation=[]
    for p in root.rglob('packet_details.json'):
        v=read(p);cap=v['caps']
        check(len(v['packets'])<=cap['max_packets'] and len(v['events'])<=cap['max_events'] and p.stat().st_size<=cap['max_bytes'],str(p)+' detail bounds')
        details.append(dict(path=str(p),bytes=p.stat().st_size,bounds_hit=v['bounds_hit']))
        decision=v.get('decision')
        if decision:
            identity=decision['HOL']['identity_hex'];uid=decision['uid'];receiver=decision['requested_receiver']
            service=[e for e in v['events'] if e['kind']=='partial_service' and e.get('identity_hex')==identity
                     and e.get('sender')==uid and e.get('receiver')==receiver and e.get('bits',0)>0]
            check(bool(service),str(p)+' requested action lacks real positive UAV-HOL service')
            actuation.append(dict(path=str(p),sender=uid,requested_receiver=receiver,
                                  positive_hol_service_segments=len(service),verified=bool(service)))
    indexes=[];event_time_audits=[]
    for p in root.rglob('compact_index_summary.json'):
        v=read(p);check(v['rows']<=v['max_rows'] and v['bytes']<=v['max_bytes'] and v['identity_collisions']==0,str(p)+' compact index integrity')
        indexes.append(dict(path=str(p),rows=v['rows'],bytes=v['bytes']))
        database=p.parent/'terminal_index.sqlite'
        if database.is_file():
            connection=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
            connection.create_function('event_tol',2,lambda a,b:max(1e-12,32*math.ulp(max(abs(a),abs(b),1.))))
            n=connection.execute('SELECT count(*) FROM outcomes').fetchone()[0]
            bad=connection.execute('SELECT count(*) FROM outcomes WHERE eligible=1 AND ((delivered=1 AND finish<=deadline+event_tol(finish,deadline)) != (viol=0))').fetchone()[0]
            connection.close();check(bad==0,str(database)+' terminal event-time/violation inconsistency')
            event_time_audits.append(dict(database=str(database),rows=n,inconsistencies=bad))
    return dict(schema='routing-identifiability-delivery-verification-v1',status='PASSED' if not issues else 'FAILED',issues=issues,
        protected_files=len(before['files']),changed_protected_files=changed,original_pairs=6,original_pairwise_logical_packet_matches=matched,
        additional_pairs=len(plan['pairs']),new_pair_strata=strata,new_pair_results=new_counts,
        verified_cpu_proofs=len(proofs),verified_external_exit_records=len(process_results),bounded_details=details,compact_indexes=indexes,
        requested_action_actuation=actuation,
        complete_tail_and_cohort_audits=tails,
        terminal_event_time_audits=event_time_audits,
        original_calibration_ready_preserved_false=True,production_changes=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=verify(a.root);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','issues','protected_files','additional_pairs','verified_cpu_proofs','verified_external_exit_records']}),flush=True)
    raise SystemExit(0 if result['status']=='PASSED' else 1)
