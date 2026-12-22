# Launches all 3 services for ATLANTA Task 1 (Speaker Verification Console)
# FastAPI ML Service (:8000), Express+MongoDB Gateway (:5000), React+Vite UI (:5173)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"
$serverDir = Join-Path $root "web\server"
$clientDir = Join-Path $root "web\client"

Write-Host "Starting FastAPI ML service on http://localhost:8000 ..." -ForegroundColor Cyan
$mlProc = Start-Process -FilePath $python -ArgumentList "-m uvicorn ml_service.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $root -PassThru

Write-Host "Starting Express + MongoDB gateway on http://localhost:5000 ..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath "node" -ArgumentList "src/index.js" -WorkingDirectory $serverDir -PassThru

Write-Host "Starting React + Vite console on http://localhost:5173 ..." -ForegroundColor Cyan
$uiProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev" -WorkingDirectory $clientDir -PassThru

Write-Host ""
Write-Host "All services running:" -ForegroundColor Green
Write-Host "  Console UI:  http://localhost:5173"
Write-Host "  Express API: http://localhost:5000/api/health"
Write-Host "  FastAPI ML:  http://localhost:8000/docs"
Write-Host ""
Write-Host "Press Ctrl+C to stop all services."

try {
    Wait-Process -Id $mlProc.Id, $apiProc.Id, $uiProc.Id
} finally {
    Stop-Process -Id $mlProc.Id, $apiProc.Id, $uiProc.Id -Force -ErrorAction SilentlyContinue
}
