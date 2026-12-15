param(
    [string]$EnvironmentDirectory = (Join-Path $env:USERPROFILE ".venvs\vietbuddha"),
    [string]$PythonExe,
    [ValidateSet("cpu", "cu118")]
    [string]$Wheel = "cpu"
)

$ErrorActionPreference = "Stop"
$environmentPython = Join-Path $EnvironmentDirectory "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $environmentPython)) {
    if ($PythonExe) {
        & $PythonExe -m venv $EnvironmentDirectory
    } else {
        & py -3.12 -m venv $EnvironmentDirectory
    }
    if ($LASTEXITCODE -ne 0) { throw "Cannot create the environment. Specify -PythonExe with a Python 3.12 executable." }
}
& $environmentPython -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix else 1)"
if ($LASTEXITCODE -ne 0) { throw "Use a dedicated Python 3.12 virtual environment." }
& $environmentPython -m pip install -r (Join-Path $PSScriptRoot "requirements-experiment.txt")
if ($LASTEXITCODE -ne 0) { throw "Experiment dependency installation failed." }
& $environmentPython -m pip install "torch==2.7.1+$Wheel" "torchvision==0.22.1+$Wheel" --index-url "https://download.pytorch.org/whl/$Wheel"
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
& $environmentPython -m pip install -r (Join-Path $PSScriptRoot "requirements-vision.txt")
if ($LASTEXITCODE -ne 0) { throw "Vision dependency installation failed." }
& $environmentPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "Check dependency conflicts above." }
& $environmentPython -c "import torch, torchvision, transformers; print('PyTorch', torch.__version__, 'CUDA available', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Vision import check failed." }
Write-Host "To activate, run: & `"$EnvironmentDirectory\Scripts\Activate.ps1`""
