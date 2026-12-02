@echo off
setlocal enabledelayedexpansion
title ZEIA Energy AI - Plataforma de Gestion Energetica Inteligente
cd /d "%~dp0"

echo ==============================================================
echo   ZEIA Energy AI - Inicio Automatico (1-Clic)
echo ==============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No se encontro Python en el sistema.
    echo Instala Python 3.11+ desde https://www.python.org/downloads/
    echo Asegurate de marcar "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creando entorno virtual .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual .venv.
        pause
        exit /b 1
    )
    echo [2/3] Instalando dependencias de backend\requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r backend\requirements.txt
    if errorlevel 1 (
        echo [ERROR] Fallo la instalacion de dependencias.
        pause
        exit /b 1
    )
) else (
    ".venv\Scripts\python.exe" -c "import fastapi, uvicorn, dotenv, edge_tts" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] Actualizando dependencias de backend\requirements.txt...
        ".venv\Scripts\pip.exe" install -r backend\requirements.txt
    )
)

echo [3/3] Iniciando ZEIA Energy AI en http://127.0.0.1:8001/
echo       Presiona Ctrl+C en esta ventana para detener el servidor.
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8001/"
".venv\Scripts\uvicorn.exe" backend.app.main:app --host 0.0.0.0 --port 8001

pause
