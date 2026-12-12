@echo off
setlocal
cd /d "%~dp0"
title Minecraft PC16
if exist "runs\dit_pc16\model.pt" goto python
if exist "dit_pc16.zip" goto python
echo Das Modell fehlt. Lege dit_pc16.zip neben start_pc.bat und starte erneut.
goto error

:python
set "PYTHON=python"
if exist ".venv-pc\Scripts\python.exe" set "PYTHON=.venv-pc\Scripts\python.exe"
"%PYTHON%" -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 (
    echo Python ab 3.10 benoetigt. Empfohlen wird Python 3.12 fuer Windows.
    goto error
)
"%PYTHON%" -c "from importlib.util import find_spec; import sys; sys.exit(not all(find_spec(m) for m in ['torch','numpy','nbtlib']))" >nul 2>nul
if not errorlevel 1 goto model
echo Beim ersten Start werden Python-Pakete fuer die CPU aus dem Internet geladen.
echo Die Installation bleibt in diesem Ordner unter .venv-pc.
choice /C JN /M "Jetzt installieren"
if errorlevel 2 exit /b 1
if not exist ".venv-pc\Scripts\python.exe" (
    python -m venv .venv-pc
    if errorlevel 1 goto error
)
set "PYTHON=.venv-pc\Scripts\python.exe"
"%PYTHON%" -m pip install -r requirements-pc.txt
if errorlevel 1 goto error

:model
if exist "runs\dit_pc16\model.pt" goto generate
"%PYTHON%" -m app.pc_bundle install dit_pc16.zip
if errorlevel 1 goto error

:generate
"%PYTHON%" -c "from datetime import datetime; from generate import main; prompt=input('Beschreibe dein Bauwerk auf Englisch (z.B. small wooden house): ').strip(); main([prompt,'--device','cpu','--offline','--run-dir','runs/dit_pc16','--output','exports/pc16-'+datetime.now().strftime('%%Y%%m%%d-%%H%%M%%S-%%f')+'.schem'])"
if errorlevel 1 goto error
echo Fertig. Die Datei liegt im Ordner exports.
pause
exit /b 0

:error
pause
exit /b 1
