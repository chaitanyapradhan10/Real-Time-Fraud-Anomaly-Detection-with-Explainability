@echo off
REM ============================================================
REM  Real-Time Fraud Detection System - One-Click Startup
REM ============================================================

echo.
echo  ========================================================
echo   Real-Time Fraud/Anomaly Detection with Explainability
echo  ========================================================
echo.

REM Check Docker is running
docker info >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo  [ERROR] Docker is not running! Please start Docker Desktop first.
    pause
    exit /b 1
)

echo  [OK] Docker is running.
echo.

REM Stop any previously running containers
echo  Stopping any previous containers...
docker compose down --remove-orphans 2>nul

echo.
echo  Building and starting all services...
echo  (This may take a few minutes on first run)
echo.

REM Build and start all services
docker compose up --build -d

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  [ERROR] Failed to start services. Check logs with: docker compose logs
    pause
    exit /b 1
)

echo.
echo  Waiting for services to be healthy...
timeout /t 20 /nobreak >nul

echo.
echo  ========================================================
echo   Services are starting up!
echo  ========================================================
echo.
echo   Dashboard:       http://localhost:8501
echo   Scoring API:     http://localhost:8000
echo   API Docs:        http://localhost:8000/docs
echo   MLflow UI:       http://localhost:5000
echo.
echo  To view logs:     docker compose logs -f
echo  To stop:          docker compose down
echo  ========================================================
echo.

REM Open the dashboard in browser
start "" http://localhost:8501

pause
