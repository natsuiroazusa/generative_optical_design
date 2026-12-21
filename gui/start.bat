@echo off
setlocal EnableExtensions EnableDelayedExpansion
rem Start the lens design GUI on Windows: double-click this file, or run   gui\start.bat [--port 8766] [--net path\to\net.pt] [--no-browser] [--no-torch]
rem Python: LENS_PY if set, else gui\.venv, else a ..\..\venv next to the checkout, else it makes gui\.venv
rem and installs numpy and torch (internet once; the CUDA build of torch when an NVIDIA GPU is there).
rem The network runs on the GPU when CUDA works (set LENS_NET_DEVICE=cpu to keep it on the CPU). Close the window or press Ctrl-C to stop.
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY="
if defined LENS_PY if exist "%LENS_PY%" set "PY=%LENS_PY%"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0..\..\venv\Scripts\python.exe" set "PY=%~dp0..\..\venv\Scripts\python.exe"
if not defined PY call :make_venv || goto :fail

rem options: --no-torch is for the launcher only; remember whether --net / --port were given
set "ARGS=" & set "HAVE_NET=0" & set "WANT_TORCH=1" & set "PORT=8765" & set "PREV="
for %%a in (%*) do (
  if /i "%%~a"=="--no-torch" ( set "WANT_TORCH=0" ) else (
    set "ARGS=!ARGS! "%%~a""
    if /i "%%~a"=="--net" set "HAVE_NET=1"
    if /i "!PREV!"=="--port" set "PORT=%%~a"
  )
  set "PREV=%%~a"
)

"%PY%" -c "import numpy" 2>nul || ( echo numpy is missing in %PY% & "%PY%" -m pip install -q numpy || goto :fail )
if "%WANT_TORCH%"=="1" (
  "%PY%" -c "import torch" 2>nul || call :install_torch
)

rem the Job B network checkpoint, if it sits next to the GUI or in Downloads
if "%HAVE_NET%"=="0" (
  for %%f in ("%CD%\net15.pt" "%CD%\net.pt" "%USERPROFILE%\Downloads\net15.pt" "%USERPROFILE%\Downloads\net.pt") do (
    if "!HAVE_NET!"=="0" if exist "%%~f" ( set "ARGS=!ARGS! --net "%%~f"" & set "HAVE_NET=1" & echo Network checkpoint: %%~f )
  )
)

rem an older copy of this GUI still listening on the port (its window left open): stop it with its worker processes
rem (and the venv's python.exe stub above it), so the new one gets the port
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $_.OwningProcess); if ($p.CommandLine -like '*server.py*') { Write-Host ('Stopping the lens GUI that was already running (pid ' + $p.ProcessId + ') ...'); taskkill /PID $p.ProcessId /T /F | Out-Null; $q = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p.ParentProcessId); if ($q.CommandLine -like '*server.py*') { taskkill /PID $q.ProcessId /T /F | Out-Null } } }" 2>nul

echo Python: %PY%
"%PY%" server.py %ARGS%
if errorlevel 1 goto :fail
exit /b 0

:make_venv
echo First run: making a Python environment in %CD%\.venv ...
py -3 -m venv .venv 2>nul || python -m venv .venv
if not exist ".venv\Scripts\python.exe" ( echo Python 3.9+ not found. Install it from python.org ^(tick "Add python.exe to PATH"^), then run this again. & exit /b 1 )
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -m pip install -q --upgrade pip
"%PY%" -m pip install -q numpy || ( echo numpy install failed ^(internet?^) & exit /b 1 )
exit /b 0

:install_torch
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  echo Installing torch with CUDA ^(one time, about 3 GB^) for Bar check, aimed moves and the network on the GPU ...
  "%PY%" -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128 && exit /b 0
  echo The CUDA build failed; trying the plain build ...
)
echo Installing torch ^(one time, about 200 MB^) for Bar check, aimed moves and the network ...
"%PY%" -m pip install -q torch || echo torch install failed: the GUI runs without it ^(exact search, built-in lj17 numbers^).
exit /b 0

:fail
echo.
echo The lens GUI stopped with an error ^(see above^).
pause
exit /b 1
