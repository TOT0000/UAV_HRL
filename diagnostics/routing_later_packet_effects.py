"""Read-only, stable-identity SQL counts of later-packet timing effects."""
import argparse
import json
import math
from pathlib import Path
import sqlite3


def run(plan_path,output):
    plan_path,output=Path(plan_path),Path(output)
    if output.exists():raise FileExistsError('use a new independent analysis output')
    plan=json.loads(plan_path.read_text(encoding='utf-8'));rows=[]
    for item in plan['pairs']:
        result=json.loads((Path(item['directory'])/'pair_result.json').read_text(encoding='utf-8'))
        if result['status']!='COMPLETED' or not result['external_rng_pair_exact']:raise ValueError('completed paired evidence required')
        t=float(item['candidate']['time_seconds']);a=Path(item['reference_directory'])/'terminal_index.sqlite';b=Path(result['alternative_directory'])/'terminal_index.sqlite'
        db=sqlite3.connect(':memory:',uri=True)
        db.execute('ATTACH DATABASE ? AS a',(a.resolve().as_uri()+'?mode=ro',));db.execute('ATTACH DATABASE ? AS b',(b.resolve().as_uri()+'?mode=ro',))
        db.create_function('event_tol',2,lambda x,y:max(1e-12,32*math.ulp(max(abs(float(x)),abs(float(y)),1.))))
        changed='abs(a.finish-b.finish)>event_tol(a.finish,b.finish)';counts={}
        conditions=[('finish_changed',changed,()),
            ('changed_not_overdue_at_decision',changed+' AND a.deadline>=?-event_tol(a.deadline,?)',(t,t)),
            ('changed_generated_after_decision',changed+' AND a.gen>?+event_tol(a.gen,?)',(t,t)),
            ('changed_delivered_timely_in_both',changed+' AND a.viol=0 AND b.viol=0',()),('timely_flips','a.viol!=b.viol',())]
        for name,condition,args in conditions:
            counts[name]=db.execute('SELECT count(*) FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE '+condition,args).fetchone()[0]
        samples=db.execute('SELECT a.pid,b.pid,a.task,a.gen,a.deadline,a.finish,b.finish,a.viol,b.viol FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE '+changed+' AND a.deadline>=?-event_tol(a.deadline,?) LIMIT 4',(t,t)).fetchall()
        db.close();rows.append(dict(pair_id=item['pair_id'],stratum=item['stratum'],intervention_seconds=t,
            current_hol_overdue=not item['candidate']['hol']['decision_not_overdue'],counts=counts,
            example_columns=['ref_pid','alt_pid','task','generation','deadline','ref_finish','alt_finish','ref_viol','alt_viol'],examples=samples))
    result=dict(schema='routing-additional-later-packet-effects-v1',packet_join='stable source/capture/generation key, not integer IDs',
        event_tolerance='max(1e-12,32*ulp(max(abs(times),1)))',all_timely_flips_zero=all(r['counts']['timely_flips']==0 for r in rows),rows=rows)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.plan,a.output);print(json.dumps(dict(pairs=len(r['rows']),all_timely_flips_zero=r['all_timely_flips_zero'])))
