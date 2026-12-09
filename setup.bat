@echo off
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Could not find Python. Install Python 3.10-3.13 from python.org and run this again.
  goto :fail
)

rem --- 1. virtual environment ---
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment in .venv ...
  %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" --version

rem --- 2. packages ---
"%VPY%" -m pip install --upgrade pip || goto :fail
echo Installing PyTorch with CUDA ...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail
"%VPY%" -m pip install -r requirements.txt || goto :fail
"%VPY%" -m ipykernel install --user --name sd15 --display-name "Python (sd15)" || goto :fail
"%VPY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

rem --- 3. model download (outside the notebook) ---
echo Downloading models ...
"%VPY%" preparation\download_models.py || goto :fail

echo.
echo Setup complete. Open txt2img.ipynb and pick the "Python (sd15)" kernel.
pause
exit /b 0

:fail
echo.
echo Setup failed - see the error above.
pause
exit /b 1
