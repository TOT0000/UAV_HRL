# Formal comparison command only. This script launches a fresh1500-episode run when explicitly invoked.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'C:\Users\admin\Desktop\112503003\UAV_HRL'
conda activate 'C:\Users\admin\Desktop\112503003\envs\uav_hrl'
python -u -X utf8 .\run_experiment.py td3_dinkelbach `
    --episodes 1500 `
    --episode-seconds 500 `
    --seed 20260817 `
    --checkpoint-interval 50 `
    --movement-ablation A `
    --movement-control-variant height_feasible_antisat `
    --movement-antisat-logit-limit 3.0 `
    --movement-antisat-beta 0.001 `
    --task-reassignment-trigger-mode new_roi_periodic `
    --task-reassignment-interval-seconds 20 `
    --routing-mode gs_reachable `
    --mutual-next-hop-guard on `
    --td3-delay-cost on `
    --td3-delay-cost-scale-packets 10 `
    --td3-delay-cost-eta 0.05 `
    --training-manifest 'C:\Users\admin\Desktop\112503003\results\periodic_20s\td3_dinkelbach\run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686\scenario_manifest.json' `
    --output-root 'C:\Users\admin\Desktop\112503003\results\height_feasible_antisat\A'
if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
