$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$pyPath = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
& $pyPath -m sanet.cli prepare --config configs/synthetic.yaml
if ($LASTEXITCODE) { throw 'Fixture preparation failed' }
& $pyPath -m sanet.cli train --config configs/synthetic.yaml --epochs 1 --smoke --run-dir ../runs/synthetic-smoke
if ($LASTEXITCODE) { throw 'Smoke training failed (existing run: use a new run directory)' }
& $pyPath -m sanet.cli infer --checkpoint ../runs/synthetic-smoke/best.pt --input ../data/synthetic/synthetic_6.png --output ../runs/synthetic-smoke/demo
if ($LASTEXITCODE) { throw 'Inference failed' }
& $pyPath -m sanet.cli report --run-dir ../runs/synthetic-smoke
