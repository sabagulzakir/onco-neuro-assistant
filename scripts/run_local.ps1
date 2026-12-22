# Start both FastAPI backend and Streamlit frontend locally
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv314\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
}
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found at .venv314 or .venv. Run 'python -m venv .venv' and install requirements first."
}

foreach ($Port in 8000, 8501) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port is already in use, maybe by another copy of this app. Close that one first, then run this script again."
    }
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

try {
    Write-Host "Starting Streamlit frontend on http://127.0.0.1:8501 ..." -ForegroundColor Green
    & $Python -m streamlit run frontend/app.py
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force
    }
}
