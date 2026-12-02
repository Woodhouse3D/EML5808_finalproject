@echo off
setlocal

set "VENV_DIR=C:\venvs\pinn_env"
set "SCRIPT_DIR=%~dp0"

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found at "%VENV_DIR%".
    pause
    exit /b 1
)

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo ERROR: Could not activate the virtual environment.
    pause
    exit /b 1
)

set "PYTHONPATH=%SCRIPT_DIR%..;%PYTHONPATH%"
pushd "%SCRIPT_DIR%"
python test.py
set "TRAIN_EXIT_CODE=%ERRORLEVEL%"
popd

if not "%TRAIN_EXIT_CODE%"=="0" (
    echo Training or validation exited with code %TRAIN_EXIT_CODE%.
)
pause
exit /b %TRAIN_EXIT_CODE%
