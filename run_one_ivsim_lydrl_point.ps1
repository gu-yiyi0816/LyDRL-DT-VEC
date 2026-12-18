param(
    [Parameter(Mandatory = $true)]
    [string]$Csi,

    [Parameter(Mandatory = $true)]
    [int]$Action
)

$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$python = Join-Path $root 'venv/Scripts/python.exe'
$wrapper = Join-Path $root 'single_episode_to_average.py'
$outputDir = Join-Path $root ("IVsim/learning, V=1.0e+09, Amean=1.0 Mbps (poisson), csi=$Csi, er=0.01, act=$Action, lr=1e-03")

Write-Host "[RUN] act=$Action csi=$Csi"
& $python -u (Join-Path $root 'main.py') --mode learning --seed 42 --amean-mbps 1.0 --error-level 0.01 --csi-var $Csi --n-actions $Action --learning-rate 1e-3 --num-slots 5000 --num-episodes 1 --training-interval 5 --batch-size 64 --skip-plots --no-early-stop

if ($LASTEXITCODE -ne 0) {
    throw "LyDRL run failed for act=$Action csi=$Csi"
}

$raw = Get-ChildItem $outputDir -File -Filter '*.pickle' | Where-Object {
    $_.Name -notmatch '^(average_results|memory|vehicles|server)\.pickle$'
} | Sort-Object LastWriteTime -Descending | Select-Object -First 1

if ($null -eq $raw) {
    throw "raw result pickle not found for act=$Action csi=$Csi"
}

& $python -u $wrapper --input $raw.FullName --output (Join-Path $outputDir 'average_results.pickle') --training-interval 5

if ($LASTEXITCODE -ne 0) {
    throw "average wrapper failed for act=$Action csi=$Csi"
}

Write-Host "[OK] act=$Action csi=$Csi"
