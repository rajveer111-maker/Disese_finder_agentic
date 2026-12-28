@echo off
cd /d "%~dp0"
echo ============================================================
echo   ANDI-RF 3-Subject Stimulus & Event Logger (Windows)
echo ============================================================
echo.
echo [1] Open Browser App (Recommended - Voice + Beeps + Auto CSV)
echo [2] Run Python Tkinter App (run_3sub_stimulus_cue.py)
echo.
set /p choice="Choose [1 or 2, default=1]: "
if "%choice%"=="2" (
    python run_3sub_stimulus_cue.py
) else (
    start "" "ANDI_RF_Stimulus_Cue_Mac.html"
)
