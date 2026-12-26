@echo off
title Piper Voice Studio - Eskandalo System
cd /d "%~dp0"

echo ===================================================
echo       Piper Voice Studio - Eskandalo System
echo ===================================================
echo Verificando componentes basicos de Python...

set "PY_EXE="
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    set "PY_EXE=python"
)

if not defined PY_EXE (
    if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    )
)

if not defined PY_EXE (
    echo.
    echo [PRIMER INICIO] Python no esta instalado. Descargando Python 3.11.9...
    curl.exe -L -o "%TEMP%\python-3.11.9-amd64.exe" https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo [ERROR] No se pudo descargar Python 3.11.9 automaticamente.
        pause
        exit /b %ERRORLEVEL%
    )
    echo Instalando Python 3.11.9 silenciosamente...
    "%TEMP%\python-3.11.9-amd64.exe" /quiet InstallAllUsers=0 PrependPath=1 TargetDir="%LOCALAPPDATA%\Programs\Python\Python311"
    if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    ) else (
        echo.
        echo [ERROR] No se pudo completar la instalacion de Python 3.11.9.
        pause
        exit /b 1
    )
)

"%PY_EXE%" -c "import customtkinter" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [PRIMER INICIO] Instalando CustomTkinter para la interfaz grafica...
    "%PY_EXE%" -m pip install customtkinter
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo [ERROR] No se pudo instalar CustomTkinter automaticamente.
        echo Asegurate de tener conexion a Internet.
        pause
        exit /b %ERRORLEVEL%
    )
)

echo Iniciando Piper Voice Studio...
"%PY_EXE%" app.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo La aplicacion ha finalizado con codigo de salida: %ERRORLEVEL%
    pause
)
