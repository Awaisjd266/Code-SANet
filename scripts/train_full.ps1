param([switch]$Download, [switch]$PublishResults, [switch]$Background)
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$r1Path = Split-Path -Parent $projectPath
$gpuPython = Join-Path $r1Path 'gpu-venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $gpuPython)) { throw 'Run scripts/setup_gpu.ps1 first' }
$env:TORCH_HOME = Join-Path $r1Path 'cache\torch'
$env:MPLCONFIGDIR = Join-Path $r1Path 'cache\matplotlib'
$env:OMP_NUM_THREADS = '4'
$arguments = @('scripts/run_full_benchmark.py')
if ($Download) { $arguments += '--download' }
if ($PublishResults) { $arguments += '--publish-results' }
Set-Location -LiteralPath $projectPath
if ($Background) {
    $logDirectory = Join-Path $r1Path 'runs\culane-full-seed42'
    New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
    $process = Start-Process -FilePath $gpuPython -ArgumentList $arguments -WorkingDirectory $projectPath -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logDirectory 'stdout.log') -RedirectStandardError (Join-Path $logDirectory 'stderr.log')
    $process.Id | Set-Content -LiteralPath (Join-Path $logDirectory 'process_id.txt')
    Write-Output "Started full benchmark process $($process.Id); inspect pipeline_status.json and progress.json."
} else {
    & $gpuPython @arguments
    if ($LASTEXITCODE) { throw 'Benchmark stopped; inspect saved status and logs' }
}
