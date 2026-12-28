#!/bin/bash
cd "$(dirname "$0")"
echo "============================================================"
echo "  ANDI-RF 3-Subject Stimulus & Event Logger (macOS)"
echo "============================================================"
echo ""
echo "[1] Open Browser App (Recommended - Voice + Beeps + Auto CSV)"
echo "[2] Run Python Tkinter App (run_3sub_stimulus_cue.py)"
echo ""
read -p "Choose [1 or 2, default=1]: " choice
if [ "$choice" = "2" ]; then
    python3 run_3sub_stimulus_cue.py
else
    open "ANDI_RF_Stimulus_Cue_Mac.html"
fi
