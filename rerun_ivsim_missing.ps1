param(
    [int]$WorkerId = 0,
    [int]$WorkerCount = 1,
    [switch]$PlotWhenDone
)

$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$pythonExe = Join-Path $root 'venv/Scripts/python.exe'
$mainPy = Join-Path $root 'main.py'
$wrapPy = Join-Path $root 'single_episode_to_average.py'
$plotPy = Join-Path $root 'IVsim_csi_error_plot.py'
$ivsimRoot = Join-Path $root 'IVsim'
$logDir = Join-Path $ivsimRoot 'recompute_logs'

New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

if ($WorkerCount -lt 1) {
    throw 'WorkerCount must be >= 1'
}
if ($WorkerId -lt 0 -or $WorkerId -ge $WorkerCount) {
    throw 'WorkerId must satisfy 0 <= WorkerId < WorkerCount'
}

function Test-HasAverageResults {
    param([string]$DirPath)

    if (Test-Path (Join-Path $DirPath 'average_results.pickle')) {
        return $true
    }

    $resultDirs = Get-ChildItem -Path $DirPath -Directory -Filter 'results_*' -ErrorAction SilentlyContinue
    foreach ($resultDir in $resultDirs) {
        if (Test-Path (Join-Path $resultDir.FullName 'average_results.pickle')) {
            return $true
        }
    }

    return $false
}

function Get-RawSingleEpisodePickle {
    param([string]$DirPath)

    Get-ChildItem -Path $DirPath -File -Filter '*.pickle' -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notin @('vehicles.pickle', 'server.pickle', 'memory.pickle', 'average_results.pickle') } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
}

function Invoke-Task {
    param(
        [string]$Label,
        [string[]]$CommandArgs,
        [string]$RunDir
    )

    $safeLabel = ($Label -replace '[^A-Za-z0-9._-]', '_')
    $logFile = Join-Path $logDir ($safeLabel + '.log')

    Write-Host "[RUN] $Label"
    Write-Host "[CMD] $pythonExe $mainPy $($CommandArgs -join ' ')"
    & $pythonExe $mainPy @CommandArgs 2>&1 | Tee-Object -FilePath $logFile
    if ($LASTEXITCODE -ne 0) {
        throw "main.py failed for $Label. See $logFile"
    }

    $rawPickle = Get-RawSingleEpisodePickle -DirPath $RunDir
    if ($null -eq $rawPickle) {
        throw "No raw single-episode pickle found for $Label in $RunDir"
    }

    & $pythonExe $wrapPy '--input' $rawPickle.FullName '--output' (Join-Path $RunDir 'average_results.pickle') 2>&1 | Tee-Object -FilePath $logFile -Append
    if ($LASTEXITCODE -ne 0) {
        throw "single_episode_to_average.py failed for $Label. See $logFile"
    }

    Write-Host "[OK]  $Label"
}

$targets = @(
    @{ mode='learning'; dirMode='learning'; csi='0.00'; act='50';  lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.00'; act='100'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.00'; act='100'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.00'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.02'; act='50';  lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.02'; act='100'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.02'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.02'; act='150'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.05'; act='50';  lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.05'; act='100'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.05'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.05'; act='150'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.10'; act='50';  lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.10'; act='100'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='learning'; dirMode='learning'; csi='0.10'; act='150'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.15'; act='50';  lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.15'; act='100'; lrArg='1e-4'; lrDir='1e-04' },
    @{ mode='learning'; dirMode='learning'; csi='0.15'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='exhausted'; dirMode='exhausted search'; csi='0.00'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='exhausted'; dirMode='exhausted search'; csi='0.02'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='exhausted'; dirMode='exhausted search'; csi='0.05'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='exhausted'; dirMode='exhausted search'; csi='0.10'; act='150'; lrArg='1e-3'; lrDir='1e-03' },
    @{ mode='exhausted'; dirMode='exhausted search'; csi='0.15'; act='150'; lrArg='1e-3'; lrDir='1e-03' }
)

$pending = @()
foreach ($target in $targets) {
    $dirName = "$($target.dirMode), V=1.0e+09, Amean=1.0 Mbps (poisson), csi=$($target.csi), er=0.01, act=$($target.act), lr=$($target.lrDir)"
    $runDir = Join-Path $ivsimRoot $dirName
    if (-not (Test-Path $runDir)) {
        New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    }
    if (-not (Test-HasAverageResults -DirPath $runDir)) {
        $pending += [pscustomobject]@{
            Label = "$($target.mode)_csi$($target.csi)_act$($target.act)_lr$($target.lrDir)"
            RunDir = $runDir
            Args = @(
                '--mode', $target.mode,
                '--seed', '42',
                '--amean-mbps', '1.0',
                '--error-level', '0.01',
                '--csi-var', $target.csi,
                '--n-actions', $target.act,
                '--learning-rate', $target.lrArg,
                '--num-slots', '5000',
                '--num-episodes', '1',
                '--skip-plots',
                '--quiet',
                '--no-early-stop'
            )
        }
    }
}

$assigned = @()
for ($index = 0; $index -lt $pending.Count; $index++) {
    if (($index % $WorkerCount) -eq $WorkerId) {
        $assigned += $pending[$index]
    }
}

Write-Host "[INFO] pending total : $($pending.Count)"
Write-Host "[INFO] worker       : $WorkerId / $WorkerCount"
Write-Host "[INFO] assigned     : $($assigned.Count)"

foreach ($job in $assigned) {
    Invoke-Task -Label $job.Label -CommandArgs $job.Args -RunDir $job.RunDir
}

if ($PlotWhenDone) {
    & $pythonExe $plotPy
    if ($LASTEXITCODE -ne 0) {
        throw 'IVsim plot rebuild failed.'
    }
}

Write-Host '[DONE] worker finished.'
