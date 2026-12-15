param(
    [string]$EnvironmentDirectory = (Join-Path $env:USERPROFILE ".venvs\vietbuddha"),
    [string]$PythonExe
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
Write-Host "Base environment ready at $EnvironmentDirectory"
