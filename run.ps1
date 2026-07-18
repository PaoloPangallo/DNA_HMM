# run.ps1
# Script to launch the GenomeHMM Explorer project (backend and frontend) on Windows.

Clear-Host
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "      GenomeHMM Explorer Launcher        " -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

$root = $PSScriptRoot
if ([string]::IsNullOrEmpty($root)) {
    $root = Get-Location
}

# 1. Verify/Setup Backend
$venvPath = Join-Path $root "backend\.venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[!] Backend virtual environment not found at: backend\.venv" -ForegroundColor Yellow
    $response = Read-Host "Would you like to create and setup the backend virtual environment now? (y/n)"
    if ($response -eq 'y' -or $response -eq 'Y') {
        Write-Host "Creating virtual environment..." -ForegroundColor Gray
        # Try py launcher first (standard on Windows for specific python versions)
        $pythonInstalled = $false
        try {
            Start-Process py -ArgumentList "-3.12 -m venv backend\.venv" -Wait -NoNewWindow -ErrorAction Stop
            $pythonInstalled = $true
        } catch {
            # Fallback to general python if py launcher is not available
            try {
                Start-Process python -ArgumentList "-m venv backend\.venv" -Wait -NoNewWindow -ErrorAction Stop
                $pythonInstalled = $true
            } catch {
                Write-Host "[-] Python is not installed or not in the PATH." -ForegroundColor Red
                Write-Host "Please install Python 3.12 and try again." -ForegroundColor Yellow
                exit 1
            }
        }
        
        if (Test-Path $venvPython) {
            Write-Host "Installing backend dependencies (pip install -e backend[dev])..." -ForegroundColor Gray
            Start-Process $venvPython -ArgumentList "-m pip install -e backend[dev]" -Wait -NoNewWindow
            Write-Host "[+] Backend setup completed successfully!" -ForegroundColor Green
        } else {
            Write-Host "[-] Failed to create the virtual environment." -ForegroundColor Red
            exit 1
        }
    } else {
        Write-Host "[-] Execution aborted. Please set up the backend environment first." -ForegroundColor Red
        exit 1
    }
}

# 2. Verify/Setup Frontend
$vitePath = Join-Path $root "frontend\node_modules\vite"
if (-not (Test-Path $vitePath)) {
    Write-Host "[!] Frontend dependencies (vite) not found in frontend\node_modules" -ForegroundColor Yellow
    $response = Read-Host "Would you like to install frontend dependencies now? (y/n)"
    if ($response -eq 'y' -or $response -eq 'Y') {
        Write-Host "Installing frontend dependencies (npm ci)..." -ForegroundColor Gray
        $frontendDir = Join-Path $root "frontend"
        
        # Run npm ci
        Start-Process npm -ArgumentList "ci" -WorkingDirectory $frontendDir -Wait -NoNewWindow
        
        # Install Playwright Chromium
        Write-Host "Installing Playwright chromium browser..." -ForegroundColor Gray
        Start-Process npx -ArgumentList "playwright install chromium" -WorkingDirectory $frontendDir -Wait -NoNewWindow
        
        Write-Host "[+] Frontend setup completed successfully!" -ForegroundColor Green
    } else {
        Write-Host "[-] Execution aborted. Please install frontend dependencies first." -ForegroundColor Red
        exit 1
    }
}

# 3. Clean up existing processes on target ports (5173, 5174, 8000)
Write-Host "[*] Checking for lingering processes on ports 5173, 5174, and 8000..." -ForegroundColor Gray
$ports = @(5173, 5174, 8000)
foreach ($port in $ports) {
    $connections = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    foreach ($conn in $connections) {
        $procId = $conn.OwningProcess
        if ($procId -and $procId -gt 4) {
            $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host "Stopping lingering process $($proc.ProcessName) (PID: $procId) on port $port..." -ForegroundColor Yellow
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

# 4. Start Backend
Write-Host "[+] Launching Backend (FastAPI / Uvicorn) in a new window..." -ForegroundColor Green
$backendFolder = Join-Path $root "backend"
$backendCmd = "& '$venvPython' -m uvicorn genomehmm.api.app:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$backendFolder'; $backendCmd"

# 5. Start Frontend
Write-Host "[+] Launching Frontend (Vite / React) in a new window..." -ForegroundColor Green
$frontendFolder = Join-Path $root "frontend"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$frontendFolder'; npx vite --host 127.0.0.1 --port 5173"

Write-Host ""
Write-Host "=========================================" -ForegroundColor Green
Write-Host "  Both servers are starting up!" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Green
Write-Host "Backend API:  http://127.0.0.1:8000" -ForegroundColor Gray
Write-Host "Frontend App: http://127.0.0.1:5173" -ForegroundColor Gray
Write-Host ""
Write-Host "Note: To stop the servers, simply close the opened PowerShell windows." -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Green
