# ============================================================================
# Umbrella Security Solutions - CCTV scanner launcher
# ============================================================================
# Runs the interactive menu. Folder is optional.
#
# Usage:
#   .\start.ps1                      -> menu, prompt for folder
#   .\start.ps1 "FOLDER_PATH"        -> menu, folder pre-filled
# ============================================================================

param(
    [Parameter(Mandatory = $false, Position = 0, HelpMessage = "Optional folder")]
    [string]$Folder = ""
)

$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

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

if ($Folder -and -not (Test-Path $Folder -PathType Container)) {
    Write-Host ""
    Write-Host "ERROR: '$Folder' is not a folder." -ForegroundColor Red
    Write-Host ""
    exit 1
}

if ($Folder) {
    & $venvPython -m src.cli $Folder
} else {
    & $venvPython -m src.cli
}