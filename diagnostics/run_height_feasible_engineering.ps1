param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$RepoDirectory = Split-Path -Parent $PSScriptRoot
$TaskWorkspace = Split-Path -Parent $RepoDirectory
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $TaskWorkspace ('results\height_feasible_antisat_engineering\repro_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ'))
}
if (Test-Path -LiteralPath $OutputDirectory) { throw "Output already exists: $OutputDirectory" }
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
$TaskOutputPath = (Resolve-Path -LiteralPath $OutputDirectory).Path
Set-Location -LiteralPath $RepoDirectory
& (Join-Path $TaskWorkspace 'envs\uav_hrl\python.exe') -B -u -X utf8 -X faulthandler `
    .\diagnostics\cpu_diagnosis_launcher.py `
    --runtime (Join-Path $TaskWorkspace 'results\delay_dual_diagnosis\20261209_v1\cpu_torch_runtime') `
    --proof (Join-Path $TaskOutputPath 'engineering_runtime.json') `
    -- .\diagnostics\run_height_feasible_engineering.py --output-dir $TaskOutputPath
if ($LASTEXITCODE -ne 0) { throw "Engineering run failed with exit code $LASTEXITCODE" }
