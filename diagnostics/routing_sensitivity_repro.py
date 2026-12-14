"""Fast, read-only reproduction of the six-pair identifiability symptom."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibrate_episode_rate_global import calibrate_layer,load_route_records,route_provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route-records',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--require-identified',action='store_true')
    args=p.parse_args()
    provenance,_=route_provenance(args.route_records)
    result,pairs,_=calibrate_layer(load_route_records(args.route_records),'routing',replicates=4096)
    report=dict(schema='routing-sensitivity-reproduction-v1',status=result['status'],
                pairs=len(pairs),all_delta_F_zero=all(r['delta_F']==0 for r in pairs),
                all_delta_D_zero=all(r['delta_D']==0 for r in pairs),
                K_route=result['K'],train_scales=result['train_scales'],
                reasons=result['reasons'],source_execution_audits=provenance)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError('use a fresh diagnostic artifact')
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','pairs','all_delta_F_zero','all_delta_D_zero','K_route']}),flush=True)
    if args.require_identified and report['status']!='CALIBRATED':raise SystemExit(1)


if __name__=='__main__':main()
