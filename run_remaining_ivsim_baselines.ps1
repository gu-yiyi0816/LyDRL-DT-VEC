$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$python = Join-Path $root 'venv/Scripts/python.exe'
$wrapper = Join-Path $root 'single_episode_to_average.py'
$mode = 'ex' + 'hausted'

function Start-BaselineRun {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Csi
    )

    $outputDir = Join-Path $root ("IVsim/exhausted search, V=1.0e+09, Amean=1.0 Mbps (poisson), csi=$Csi, er=0.01, act=150, lr=1e-03")

    Write-Host "[RUN] csi=$Csi"
    & $python -u (Join-Path $root 'main.py') --mode $mode --seed 42 --amean-mbps 1.0 --error-level 0.01 --csi-var $Csi --n-actions 150 --learning-rate 1e-3 --num-slots 5000 --num-episodes 1 --skip-plots --no-early-stop

    if ($LASTEXITCODE -ne 0) {
        throw "baseline run failed for csi=$Csi"
    }

    $raw = Get-ChildItem $outputDir -File -Filter '*.pickle' | Where-Object {
        $_.Name -notmatch '^(average_results|memory|vehicles|server)\.pickle$'
    } | Sort-Object LastWriteTime -Descending | Select-Object -First 1

    if ($null -eq $raw) {
        throw "raw result pickle not found for csi=$Csi"
    }

    & $python -u $wrapper --input $raw.FullName --output (Join-Path $outputDir 'average_results.pickle')

    if ($LASTEXITCODE -ne 0) {
        throw "average wrapper failed for csi=$Csi"
    }

    Write-Host "[OK] csi=$Csi"
}

foreach ($csi in @('0.10', '0.15')) {
    Start-BaselineRun -Csi $csi
}