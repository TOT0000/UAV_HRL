param(
    [string]$OutputDirectory = 'C:\Users\admin\Desktop\112503003\results\altitude_boundary_diagnosis\20261210_reproduction',
    [ValidateRange(1,3)][int]$Workers = 3
)
$ErrorActionPreference = 'Stop'
$Workspace = 'C:\Users\admin\Desktop\112503003'
$Repo = Join-Path $Workspace 'UAV_HRL'
$Python = Join-Path $Workspace 'envs\uav_hrl\python.exe'
$Runtime = Join-Path $Workspace 'results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime'
if (Test-Path -LiteralPath $OutputDirectory) {
    throw 'Output directory already exists. Choose a fresh directory; original artifacts are preserved.'
}
Set-Location -LiteralPath $Repo
function Invoke-DiagnosisPython {
    param([string[]]$Arguments)
    & $Python -B -u -X utf8 @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Diagnosis command failed: $Arguments" }
}
function Invoke-IsolatedCpu {
    param([string]$ProofName, [string[]]$ProgramArguments)
    $CpuArguments = @('-X','faulthandler','diagnostics\cpu_diagnosis_launcher.py',
        '--runtime',$Runtime,'--proof',(Join-Path $OutputDirectory $ProofName),'--') + $ProgramArguments
    Invoke-DiagnosisPython -Arguments $CpuArguments
}

Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_protection.py','--output',(Join-Path $OutputDirectory 'protection_before.json'))
Copy-Item -LiteralPath (Join-Path $Repo 'docs\altitude_boundary_analysis_plan.json') -Destination (Join-Path $OutputDirectory 'analysis_plan.json')
Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_q.py','--output',(Join-Path $OutputDirectory 'q_source_audit.json'))
Invoke-IsolatedCpu -ProofName 'prepare_runtime.json' -ProgramArguments @('diagnostics\altitude_boundary_runner.py','prepare','--output',$OutputDirectory)
Invoke-IsolatedCpu -ProofName 'tests_runtime_final.json' -ProgramArguments @('diagnostics\run_altitude_boundary_tests.py',
    '--output-dir',(Join-Path $OutputDirectory 'tests_final'),'--modules','test_altitude_boundary_q',
    'test_altitude_boundary_analysis','test_movement_diagnosis_snapshot','test_movement_diagnosis_reward',
    'test_movement_diagnosis_flow','test_movement_critic_encoding')
Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_batch.py','sources','--workers',"$Workers",'--output',$OutputDirectory)
Invoke-IsolatedCpu -ProofName 'branches_runtime.json' -ProgramArguments @('diagnostics\altitude_boundary_runner.py','branches','--output',$OutputDirectory)
Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_batch.py','baselines','--workers',"$Workers",'--output',$OutputDirectory)
Invoke-IsolatedCpu -ProofName 'baseline_gate_runtime.json' -ProgramArguments @('diagnostics\altitude_boundary_runner.py','baseline-gate','--output',$OutputDirectory)
Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_batch.py','nonbaseline','--workers',"$Workers",'--output',$OutputDirectory)
Invoke-DiagnosisPython -Arguments @('diagnostics\verify_altitude_boundary.py','--output',$OutputDirectory)
Invoke-DiagnosisPython -Arguments @('diagnostics\altitude_boundary_protection.py','--verify',(Join-Path $OutputDirectory 'protection_before.json'),
    '--output',(Join-Path $OutputDirectory 'protection_after.json'))
Invoke-DiagnosisPython -Arguments @('diagnostics\analyze_altitude_boundary.py','--output-dir',$OutputDirectory)
