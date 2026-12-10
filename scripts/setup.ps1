param([string]$Python = "python")
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$r1Path = Split-Path -Parent (Get-Location).Path
$env:PIP_CACHE_DIR = Join-Path $r1Path 'cache\pip'
$env:TORCH_HOME = Join-Path $r1Path 'cache\torch'
$env:MPLCONFIGDIR = Join-Path $r1Path 'cache\matplotlib'
if (!(Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $Python -m venv .venv
    if ($LASTEXITCODE) { throw 'venv creation failed' }
}
$pyPath = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath 'requirements-lock-windows-cpu.txt') {
    & $pyPath -m pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
} else {
    & $pyPath -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
    & $pyPath -m pip install -e '.[app,dev]'
}
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $pyPath -m pip install --no-deps -e .
if ($LASTEXITCODE) { throw 'Project installation failed' }
& $pyPath -m sanet.cli doctor
