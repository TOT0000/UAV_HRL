param(
    [string]$ResultsRoot = 'C:\Users\admin\Desktop\112503003\results',
    [int]$MaxFiles = 120,
    [long]$MaxFileBytes = 10485760
)
$ErrorActionPreference = 'Stop'
$resolvedRoot = [IO.Path]::GetFullPath($ResultsRoot)
$logPath = Join-Path $resolvedRoot 'movement_diagnosis\audit_storage_compression.jsonl'
$files = Get-ChildItem -LiteralPath $resolvedRoot -Recurse -File -Filter 'ep_*.json*' |
    Where-Object {
        $_.Directory.Name -eq 'routing_cost_audit' -and
        $_.Length -le $MaxFileBytes -and
        ($_.Attributes -band [IO.FileAttributes]::Compressed) -eq 0 -and
        ($_.Extension -eq '.json' -or (Test-Path -LiteralPath (Join-Path $_.Directory.FullName ($_.BaseName + '.json'))))
    } | Sort-Object Length | Select-Object -First $MaxFiles
$completed = 0
foreach ($file in $files) {
    if (-not $file.FullName.StartsWith($resolvedRoot + '\')) { throw 'Unexpected audit path' }
    $before = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    $compressionOutput = & compact.exe /C /F $file.FullName 2>&1
    if ($LASTEXITCODE -ne 0) { throw ($compressionOutput -join [Environment]::NewLine) }
    $after = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    if ($before -ne $after) { throw "Content changed during compression: $($file.FullName)" }
    $entry = [pscustomobject]@{
        path=$file.FullName; bytes=$file.Length; sha256_before=$before; sha256_after=$after;
        verified=$true; compressed=(((Get-Item -LiteralPath $file.FullName).Attributes -band [IO.FileAttributes]::Compressed) -ne 0);
        utc=[DateTime]::UtcNow.ToString('o'); method='NTFS compact /C /F';
        authorization='User explicitly authorized compression of completed routing audit records, retaining contents and paths.'
    }
    $entry | ConvertTo-Json -Compress | Add-Content -LiteralPath $logPath -Encoding utf8
    $completed++
}
[pscustomobject]@{verified_files=$completed; audit_log=$logPath} | ConvertTo-Json
