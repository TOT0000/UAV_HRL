"""One full 500-second integration run; reduced warmup is for testing only."""
from __future__ import annotations
import argparse
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-file',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261219)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--allow-uncalibrated-test-scales',action='store_true',
                        help='engineering validation only: identity routing cost units; never marks calibration ready')
    args=parser.parse_args()
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():
        raise RuntimeError('run through diagnostics/cpu_diagnosis_launcher.py')
    torch.set_num_threads(1)
    from HRL_task_aware import formal_training_config,train
    from episode_rate_config import episode_rate_overrides
    from experiment_config import MethodSpec
    from scenario_manifest import generate_manifest,ScenarioManifest
    output=args.output_dir.resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError('use a fresh standalone integration directory')
    output.mkdir(parents=True,exist_ok=True)
    cli=SimpleNamespace(delay_constraint_mode='episode_rate_global',
        episode_rate_calibration_file=str(args.calibration_file),
        episode_rate_diagnostic_episodes=[],episode_rate_diagnostic_max_records=0)
    calibration=json.loads(args.calibration_file.read_text(encoding='utf-8-sig'))
    using_test_scale=False
    if args.allow_uncalibrated_test_scales and calibration['layers']['routing']['status']=='INSUFFICIENT':
        move=calibration['layers']['movement']
        if move['status']!='CALIBRATED':
            raise ValueError('movement still requires an identified TRAIN scale')
        using_test_scale=True
        # Identity units make the engineering assertions independent of any
        # proposed research scale. They are not written into the calibration.
        values=dict(delay_constraint_mode='episode_rate_global',
            episode_rate_K_move=move['K'],episode_rate_eta_move=move['multiplier_eta'],
            episode_rate_initial_mu=move['multiplier_initial'],
            episode_rate_K_route=1.,episode_rate_eta_route=1.,episode_rate_initial_lambda=1.)
    else:
        values=episode_rate_overrides(cli)
    config=formal_training_config(2 if args.resume else 1,mode='custom',
        episode_seconds=500,warmup_joint_transitions=32,
        movement_critic_start_steps=32,movement_actor_start_steps=64,
        movement_behavior_start_steps=64,batch_size=16,replay_max_size=2048,
        movement_critic_action_encoding='sin_cos',
        routing_warmup_transitions=32,random_seed=args.seed,
        task_reassignment_trigger_mode='new_roi_periodic',
        task_reassignment_interval_seconds=20,
        model_checkpoint_every=1,full_resume_every=1,
        checkpoint_root=str(output/'checkpoints'),run_directory=str(output),
        resume_dir=str(output/'checkpoints/full/ep_0001') if args.resume else None,
        enable_plots=False,enable_csv=False,**values)
    # The existing exact-resume contract pins the original training prefix.
    # Generate a true one-scene source manifest, then an explicit two-scene
    # extension; keep the history identity at its original prefix hash.
    if args.resume:
        source_manifest=ScenarioManifest.load(output/'scenario_manifest.json')
        manifest=generate_manifest('train',args.seed,2,num_gt=4)
        manifest.save(output/'scenario_manifest_extended.json')
        history_manifest_hash=source_manifest.content_hash
    else:
        manifest=generate_manifest('train',args.seed,1,num_gt=4)
        manifest.save(output/'scenario_manifest.json')
        history_manifest_hash=manifest.content_hash
    (output/('resume_config.json' if args.resume else 'config.json')).write_text(
        json.dumps(dataclasses.asdict(config),indent=2)+'\n',encoding='utf-8')
    result=train(config,scenario_manifest=manifest,method_spec=MethodSpec.parse('td3_dinkelbach'),
                 training_history_manifest_hash=history_manifest_hash)
    if result['critic_updates']<=0 or result['actor_updates']<=0:
        raise AssertionError('smoke must exercise real critic and actor updates')
    metrics=result['episode_metrics'][-1]
    ledger=metrics['episode_rate_global']['ledger']
    assert ledger['next_slot_index']==2000 and ledger['terminal']
    assert metrics['movement_transition_count']==500
    summary={key:result[key] for key in ('critic_updates','actor_updates','movement_training_lifecycle')}
    summary.update(status='COMPLETED',engineering_smoke_only=True,episodes_requested=config.total_episodes,
                   routing_calibration_status=calibration['layers']['routing']['status'],
                   uncalibrated_identity_routing_scale_for_engineering_only=using_test_scale,
                   true_horizon_seconds=500,episode_metrics=metrics,
                   production_warmup_changed=False,training_defaults_changed=False)
    (output/('resume_summary.json' if args.resume else 'summary.json')).write_text(
        json.dumps(summary,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n',encoding='utf-8')
    print(json.dumps({key:summary[key] for key in ('status','critic_updates','actor_updates','true_horizon_seconds')}),flush=True)


if __name__=='__main__':main()
