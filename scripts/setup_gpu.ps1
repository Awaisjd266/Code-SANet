param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$r1Path = Split-Path -Parent (Get-Location).Path
$env:PIP_CACHE_DIR = Join-Path $r1Path 'cache\pip'
$env:TORCH_HOME = Join-Path $r1Path 'cache\torch'
$env:MPLCONFIGDIR = Join-Path $r1Path 'cache\matplotlib'
$gpuEnvironment = Join-Path $r1Path 'gpu-venv'
$gpuPython = Join-Path $gpuEnvironment 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $gpuPython)) {
    & $Python -m venv $gpuEnvironment
    if ($LASTEXITCODE) { throw 'GPU environment creation failed' }
}
# CUDA 11.8 torch 2.7.1 retains the P620 sm_61 architecture verified on this machine.
& $gpuPython -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE) { throw 'CUDA PyTorch installation failed' }
& $gpuPython -m pip install -r requirements-lock-windows-cu118.txt --extra-index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE) { throw 'GPU dependency installation failed' }
& $gpuPython -m pip install --no-deps -e .
if ($LASTEXITCODE) { throw 'Project installation failed' }
& $gpuPython -m sanet.cli doctor
if ($LASTEXITCODE) { throw 'GPU environment check failed' }
