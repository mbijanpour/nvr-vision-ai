# ============================================================================
# Umbrella Security Solutions - CCTV scanner launcher
# ============================================================================
# Runs the two-stage CCTV pipeline against a target folder.
#
# Usage:
#   .\start.ps1 "D:\path\to\videos"
#
# This script uses the project's venv Python directly, so you never need
# to activate the venv manually.
# ============================================================================

param(
    [Parameter(Mandatory = $true, Position = 0, HelpMessage = "Path to the folder containing videos")]
    [string]$Folder
)

# Resolve the venv Python relative to this script's location, regardless of
# where the user calls the script from.
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

# Fail fast if the venv is missing.
if (-not (Test-Path $venvPython)) {
    Write-Host ""
    Write-Host "ERROR: Virtual environment not found." -ForegroundColor Red
    Write-Host "  Expected at: $venvPython" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  Create it with:" -ForegroundColor White
    Write-Host "    cd `"$PSScriptRoot`"" -ForegroundColor Gray
    Write-Host "    python -m venv venv" -ForegroundColor Gray
    Write-Host "    .\venv\Scripts\Activate.ps1" -ForegroundColor Gray
    Write-Host "    pip install -r requirements.txt" -ForegroundColor Gray
    Write-Host ""
    exit 1
}

# Fail fast if the target folder was not provided or does not exist.
if (-not (Test-Path $Folder -PathType Container)) {
    Write-Host ""
    Write-Host "ERROR: '$Folder' is not a folder." -ForegroundColor Red
    Write-Host ""
    exit 1
}

# Run the pipeline.
#   -m src.cli  tells Python to treat 'src' as a package so all the
#               internal 'from src.xxx import ...' statements resolve.
& $venvPython -m src.cli $Folder