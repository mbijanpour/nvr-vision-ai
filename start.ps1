param(
    [switch]$Gui,
    [switch]$Cli
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".\venv\Scripts\Activate.ps1")) {
    Write-Host "[ERROR] Virtual environment not found at .\venv" -ForegroundColor Red
    Write-Host "Please run: python -m venv venv" -ForegroundColor Yellow
    exit 1
}

# Activate the virtual environment
. .\venv\Scripts\Activate.ps1

# --- Direct Launch Shortcuts ---
if ($Gui) {
    Write-Host "Launching Visual Dashboard..." -ForegroundColor Magenta
    streamlit run dashboard/app.py
    exit 0
}

if ($Cli) {
    Write-Host "Launching Terminal CLI..." -ForegroundColor Green
    python -m src.cli
    exit 0
}

# --- Interactive Menu ---
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "                  N V R   V I S I O N   A I" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  [1] Terminal Interface (CLI)" -ForegroundColor Green
Write-Host "  [2] Visual Dashboard (Streamlit GUI)" -ForegroundColor Magenta
Write-Host "======================================================================" -ForegroundColor Cyan

$choice = Read-Host "Select interface [1/2] (default: 2)"

if ($choice -eq "1") {
    Write-Host "Launching Terminal CLI..." -ForegroundColor Green
    python -m src.cli
} else {
    Write-Host "Launching Streamlit Dashboard..." -ForegroundColor Magenta
    streamlit run dashboard/app.py
}