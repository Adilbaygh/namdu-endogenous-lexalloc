# NamDU-01: full reproduction run (Windows PowerShell / VS Code terminal)
# Usage (from C:\Projects\NamDU-01):
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Repeat 3   # repeat timings 3x
param([int]$Repeat = 1)

$ErrorActionPreference = "Continue"   # native stderr (pip warnings) must not abort; exit codes are checked
Set-Location -Path $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$log = "results\run_log.txt"
"NamDU-01 run started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $log -Encoding utf8

function Step($title, [scriptblock]$cmd) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
    "`n=== $title ===" | Out-File $log -Append -Encoding utf8
    & $cmd 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "STEP FAILED: $title (exit $LASTEXITCODE)" -ForegroundColor Red
        "STEP FAILED: $title" | Out-File $log -Append -Encoding utf8
        exit $LASTEXITCODE
    }
}

# 1. virtual environment
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment .venv ..." -ForegroundColor Yellow
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
}
$py = ".\.venv\Scripts\python.exe"

Step "Install packages" { & $py -m pip install --upgrade pip -q; & $py -m pip install -r requirements.txt -q }
Step "Environment"      { & $py -c "import sys,numpy,scipy,matplotlib;print(sys.version);print('numpy',numpy.__version__,'scipy',scipy.__version__,'matplotlib',matplotlib.__version__)" }
Step "Unit tests"       { & $py -m pytest -q tests }
Step "Input data"       { & $py scripts\00_export_instances.py }
Step "Table 1"          { & $py scripts\01_table1_benchmark.py }
Step "Theorem checks"   { & $py scripts\02_theorem_checks.py }
Step "Table 2"          { & $py scripts\03_scaling_table2.py --repeat $Repeat }
Step "Table 3"          { & $py scripts\04_table3_objectives.py }
Step "Figures"          { & $py scripts\05_figures.py }
Step "Report"           { & $py scripts\06_report.py }

Write-Host ""
Write-Host "DONE. Send back: results\REPORT.md (and results\run_log.txt)" -ForegroundColor Green
