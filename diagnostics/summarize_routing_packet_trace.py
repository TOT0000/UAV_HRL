"""Offline bounded comparison of completed existing-pair replay indexes."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics.routing_packet_trace import read,dump,compare_pair


def event_level_effects(directory):
    directory=Path(directory);db=sqlite3.connect(':memory:',uri=True)
    for name,variant in [('a','reference'),('b','alternative_1')]:
        db.execute(f'ATTACH DATABASE ? AS {name}',((directory/variant/'terminal_index.sqlite').resolve().as_uri()+'?mode=ro',))
    db.create_function('tol',2,lambda a,b:max(1e-12,32*math.ulp(max(abs(a),abs(b),1))))
    condition='abs(a.finish-b.finish)>tol(a.finish,b.finish)'
    q=db.execute('SELECT sum(a.viol),sum(a.gen>50),min(a.gen),max(a.gen),max(a.finish),max(b.finish) FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE '+condition).fetchone()
    packets=db.execute('SELECT a.finish,b.finish,a.useful,b.useful FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE '+condition).fetchall();db.close()
    groups={}
    for ref_finish,alt_finish,ref_useful,alt_useful in packets:
        groups.setdefault(ref_finish,[]).append(-ref_useful);groups.setdefault(alt_finish,[]).append(alt_useful)
    terms=[];curve=[]
    for moment,values in sorted(groups.items()):
        terms.extend(values);curve.append(dict(time_seconds=moment,alternative_minus_reference_cumulative_useful_bits=math.fsum(terms)))
    return dict(affected_already_violating_final_count=q[0] or 0,affected_generated_after_decision_count=q[1] or 0,
        affected_generation_min=q[2],affected_generation_max=q[3],reference_affected_last_finish=q[4],alternative_affected_last_finish=q[5],
        cumulative_delivery_difference_events=curve,final_event_level_bits_delta=curve[-1]['alternative_minus_reference_cumulative_useful_bits'] if curve else 0.,
        peak_absolute_event_level_bits_delta=max((abs(x['alternative_minus_reference_cumulative_useful_bits']) for x in curve),default=0.),
        event_curve_scope='matched packets with finish difference beyond original tolerance; identical-timing deliveries cancel exactly')


def write_timelines(path,rows):
    compact=[]
    for pair in rows:
        for variant in ['reference','alternative']:
            v=pair[variant];d=v['decision'];h=d['HOL'];t=v['decision_HOL_terminal']
            p=next((x for x in v['changed_sender_served_packets'] if x['identity_hex']==h['identity_hex']),{})
            compact.append(dict(pair_id=pair['pair_id'],variant=variant,uid=d['uid'],proposed_receiver=d['proposed_receiver'],
                requested_receiver=d['requested_receiver'],actual_changed_first_hop_receiver=t['path'][len(h['path'])],
                task=h['task_type'],logical_identity=json.dumps(h['logical_identity']),
                packet_id=h['id'],generation=h['generation_time'],deadline=h['deadline_abs'],decision_time=d['current_time'],
                age_seconds=d['known_age_seconds'],remaining_deadline_seconds=d['remaining_deadline_seconds'],
                overdue_at_decision=d['logical_deadline_has_passed'],violation_already_counted=d['legacy_violation_already_counted'],
                receiver_lock=h['hop_receiver'],prior_hop_bits_sent=h['hop_bits_sent'],HOL_payload_bits=h['size_bits'],
                HOL_remaining_bits_at_decision=h['rem_bits'],GS_finish=t['finish_time'],GS_delay_ms=1000*(t['finish_time']-h['generation_time']),
                GS_timely=t['terminal_outcome']=='on_time_delivered',path=json.dumps(t['path']),
                first_service_start=p.get('first_service_start'),last_service_end=p.get('last_service_end'),
                service_segment_count=p.get('partial_segment_count'),total_service_bits_all_hops=sum(p.get('bits_by_receiver',{}).values()),
                source_slot_sender_link_bits_UAV_only=v['source_slot_sender_link_bits_UAV_only'],
                source_slot_matching_SR_link_bits=v['source_slot_matching_SR_link_bits'],
                changed_sender_served_packets=len(v['changed_sender_served_packets'])))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(compact[0]));writer.writeheader();writer.writerows(compact)


def timeline(directory,receiver_uids=()):
    details=read(Path(directory)/'packet_details.json');decision=details['decision']
    hol_key=decision['HOL']['identity_hex'];hol=details['packets'][hol_key]
    related=[]
    for key,row in details['packets'].items():
        if 'actual_changed_sender_service' not in row['reasons']:continue
        first,terminal=row['first_observation'],row['terminal']
        events=[event for event in details['events'] if event.get('identity_hex')==key]
        partial=[event for event in events if event['kind']=='partial_service']
        related.append(dict(identity_hex=key,logical_identity=first['logical_identity'],integer_id=first['id'],
            decision_HOL=key==hol_key,task=first['task_type'],generation=first['generation_time'],
            deadline=first['deadline_abs'],first_service_start=min((e['service_start'] for e in partial if e.get('service_start') is not None),default=None),
            last_service_end=max((e['service_end'] for e in partial if e.get('service_end') is not None),default=None),
            GS_finish=None if terminal is None else terminal['finish_time'],outcome=None if terminal is None else terminal['terminal_outcome'],
            final_path=None if terminal is None else terminal['path'],partial_segment_count=len(partial),
            bits_by_receiver={str(receiver):sum(e['bits'] for e in partial if e['receiver']==receiver)
                              for receiver in sorted({e['receiver'] for e in partial})}))
    links=details['changed_slot_result']['active_links'];matching=[x for x in links if int(x['sender_id'])==decision['uid'] and int(x['receiver_id'])==decision['requested_receiver']]
    receiver_status={}
    for uid in sorted(receiver_uids):
        found=[x for x in details['packets'].values() if f'affected_queue_HOL_{uid}' in x['reasons']]
        receiver_status[str(uid)]=dict(status='GS' if uid==16 else 'present' if found else 'unknown' if details['bounds_hit'] else 'inferred_empty',
            inference='preaction observer called track(get_hol_packet(receiver)); None emits no entry; details had no cap overflow',
            matching_HOL_ids=[x['first_observation']['id'] for x in found])
    return dict(decision=decision,decision_HOL_first=hol['first_observation'],decision_HOL_terminal=hol['terminal'],
        related_receiver_boundary_HOL=receiver_status,
        source_slot_sender_link_bits_UAV_only=sum(float(x['transmitted_bits']) for x in matching if str(x['link_type']).startswith('U2')),
        source_slot_matching_SR_link_bits=sum(float(x['transmitted_bits']) for x in matching if str(x['link_type']).startswith('S2')),
        changed_sender_served_packets=related,tracked_packet_count=len(details['packets']),event_count=len(details['events']),
        bounds_hit=details['bounds_hit'])


def run(root,output):
    root=Path(root).resolve();manifest=read(root/'manifest.json');completed={p['pair_id'] for p in manifest['pairs'] if p['status']=='COMPLETED'}
    rows=[]
    for pair in read(root/'plan.json')['pairs']:
        if pair['pair_id'] not in completed:continue
        directory=Path(pair['directory']);old=read(directory/'pair_analysis.json')
        old_source=read(pair['source_pair_result'])['records'][0]['first_routing_event']
        receiver_uids={old_source['policy_action'],old_source['alternative_action']}
        comparison=compare_pair(directory/'reference',directory/'alternative_1')
        rows.append(dict(pair_id=pair['pair_id'],actual_mode=old['actual_mode'],routing_gamma=old['routing_gamma'],
            movement_gamma=old['movement_gamma'],diagnostics_global_cost_gamma=old['diagnostics_global_cost_gamma'],
            reference=timeline(directory/'reference',receiver_uids),alternative=timeline(directory/'alternative_1',receiver_uids),
            old_result_replay_exact=old['old_result_replay_exact'],external_rng_pair_exact=old['external_rng_pair_exact'],
            event_level_effects=event_level_effects(directory),
            **comparison))
    payload=dict(schema='routing-six-existing-event-replay-summary-v1',status='COMPLETED' if len(rows)==6 else 'PARTIAL',pairs=rows,
        unique_pairs=len(rows),proposed_additional_pairs=0,source_directory=str(root),
        physical_event_time_tolerance='max(1e-12,32*ulp(max(abs(t1),abs(t2),1))); raw finish bit differences separately retained',
        bounds=dict(detailed_packets_per_branch=128,detailed_events_per_branch=20000,detailed_bytes_per_branch=16*1024*1024,
                    compact_outcome_rows_per_branch=350000,compact_index_bytes_per_branch=160*1024*1024),
        original_census_early_A_not_to_be_used='Use separate census_repairs/A_scene*/reference; early A lacked held delegate and final candidate metadata',
        summary_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(output,payload)
    if rows:write_timelines(Path(output).parent/'existing_hol_timelines.csv',rows)
    print(json.dumps(dict(status=payload['status'],pairs=len(rows),
        overdue_decision_hols=sum(bool(r['reference']['decision']['logical_deadline_has_passed']) for r in rows),
        terminal_outcome_flips=sum(r['terminal_packet_comparison']['timely_flipped'] for r in rows),
        genuine_finish_differences=sum(r['terminal_packet_comparison']['finish_changed_beyond_event_tolerance'] for r in rows))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.input_dir,a.output)
