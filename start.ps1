# ============================================================================
# Umbrella Security Solutions - CCTV scanner launcher
# ============================================================================
# Runs the interactive menu. Folder path is prompted after mode selection.
#
# Usage:
#   .\start.ps1
# ============================================================================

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

# Run the pipeline.
#   -m src.cli  tells Python to treat 'src' as a package so all the
#               internal 'from src.xxx import ...' statements resolve.
& $venvPython -m src.cli