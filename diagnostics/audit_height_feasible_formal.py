"""Resolve the delivered PowerShell training command without invoking training."""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import shlex
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from diagnostics.run_height_feasible_engineering import SOURCE,OUTPUT,sha,write_json


def main():
    import torch
    if torch.cuda._is_compiled():raise RuntimeError('CPU launcher required')
    import run_experiment as cli
    from experiment_config import resolve_method_training_config
    from scenario_manifest import ScenarioManifest
    script=REPO/'diagnostics/train_height_feasible_A.ps1'
    argv=['td3_dinkelbach']
    for line in script.read_text().splitlines():
        if line.strip().startswith('--'):argv.extend(shlex.split(line.strip().rstrip('`').strip()))
    args=cli.build_parser().parse_args(argv);values=cli._resolved_values(args)
    config=cli.formal_training_config(values['episodes'],mode='train',episode_seconds=values['episode_seconds'],
        random_seed=values['seed'],warmup_joint_transitions=10000,routing_warmup_transitions=1000,batch_size=64,
        replay_max_size=50000,model_checkpoint_every=values['checkpoint_interval'],full_resume_every=values['checkpoint_interval'],
        enable_model_checkpoints=True,enable_full_resume=True,enable_plots=False,enable_csv=False,
        routing_training_diagnostics=bool(args.routing_training_diagnostics),routing_mode=args.routing_mode,
        task_reassignment_trigger_mode=args.task_reassignment_trigger_mode,
        task_reassignment_interval_seconds=args.task_reassignment_interval_seconds,
        td3_delay_cost_enabled=args.td3_delay_cost=='on',td3_delay_cost_scale_packets=args.td3_delay_cost_scale_packets,
        td3_delay_cost_eta=args.td3_delay_cost_eta,record_movement_diagnostics=bool(args.record_movement_diagnostics),
        routing_cost_audit=bool(args.routing_cost_audit),**cli.episode_rate_overrides(args),**cli._movement_cli_overrides(args))
    config=resolve_method_training_config(config,cli.MethodSpec.parse('td3_dinkelbach'))
    effective=cli.effective_training_config(config,cli.MethodSpec.parse('td3_dinkelbach'))
    original=json.loads((SOURCE/'resolved_config.json').read_text())['training_config']
    def common_differences(left,right,prefix=''):
        differences={}
        for key in sorted(set(left)&set(right)):
            path=prefix+key
            if isinstance(left[key],dict) and isinstance(right[key],dict):
                differences.update(common_differences(left[key],right[key],path+'.'))
            elif left[key]!=right[key]:differences[path]=dict(source=left[key],new=right[key])
        return differences
    differences=common_differences(original,effective)
    expected={'checkpoint_root','run_directory','enable_csv','record_reward_steps','record_reward_step_path'}
    unexpected=set(differences)-expected
    assert not unexpected,(unexpected,differences)
    manifest=ScenarioManifest.load(args.training_manifest)
    assert manifest.content_hash==ScenarioManifest.load(SOURCE/'scenario_manifest.json').content_hash
    assert manifest.episode_count==1500 and values['seed']==20260817 and args.movement_ablation=='A'
    assert args.mutual_next_hop_guard=='on'
    assert all(getattr(config,field)==10000 for field in ('movement_critic_start_steps','movement_actor_start_steps','movement_behavior_start_steps'))
    row=dict(status='PASSED',training_invoked=False,delivered_script=str(script),script_sha256=sha(script),
        argv=argv,source_manifest_path=str(args.training_manifest),source_manifest_content_hash=manifest.content_hash,
        original_A_common_configuration_differences=differences,
        intended_new_fields={key:effective[key] for key in ('movement_control_variant','movement_antisat_logit_limit','movement_antisat_beta')},
        formal_starts=dict(critic=10000,actor=10000,behavior=10000),new_config=effective,
        io_path_fields_are_not_training_hyperparameters=True)
    write_json(OUTPUT/'formal_command_audit.json',row)
    print(json.dumps({key:row[key] for key in ('status','training_invoked','formal_starts')}),flush=True)


if __name__=='__main__':main()
