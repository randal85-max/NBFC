@echo off
REM ===== Build NBFC_Intelligence_AI.exe on Windows 10/11 (needs Python 3.12+ from python.org) =====
python -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :err
python -m pytest -q || goto :err
pyinstaller --noconfirm --clean --windowed --name NBFC_Intelligence_AI ^
  --add-data "nbfc_ai\db\schema.sql;nbfc_ai\db" ^
  --collect-submodules sklearn --collect-submodules xgboost --collect-submodules langgraph ^
  --hidden-import matplotlib.backends.backend_qtagg ^
  main.py || goto :err
echo.
echo Built: dist\NBFC_Intelligence_AI\NBFC_Intelligence_AI.exe
goto :eof
:err
echo BUILD FAILED - see messages above.
exit /b 1
