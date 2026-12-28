# ANDI-RF 3-Subject Real-Time Stimulus & Recording Setup (Windows & macOS)

Synchronized stimulus cue & automatic event-timestamp logger for simultaneous **g.tec 32-ch EEG (`.mat`) + Ettus USRP B210 RF (`.h5`)** recording across 3 healthy control subjects (`HC_01`, `HC_02`, `HC_03`).

## Quick Start — macOS
1. Pull or clone the repo on your Mac:
   ```bash
   git pull origin fix/paper-consistency
   cd EMBC_2027_BioView_Agent
   ```
2. **Double-click `ANDI_RF_Stimulus_Cue_Mac.html`** (recommended — zero installation, opens in Safari/Chrome with Web Audio beeps, spoken voice cues, and auto-downloads `<SubjectID>_<timestamp>_events.csv` to `Downloads`), **or** run `./launch_mac.command` / `python3 run_3sub_stimulus_cue.py`.

## Quick Start — Windows
1. Double-click **`launch_windows.bat`** (or open **`ANDI_RF_Stimulus_Cue_Mac.html`** directly in Chrome/Edge), **or** run:
   ```powershell
   python EMBC_2027_BioView_Agent\run_3sub_stimulus_cue.py
   ```

## Files Included
- `ANDI_RF_Stimulus_Cue_Mac.html` — Cross-platform standalone browser cue app (Mac + Windows, zero dependencies).
- `run_3sub_stimulus_cue.py` — Cross-platform Python Tkinter cue app (`winsound` on Windows, `afplay`/`say` on macOS).
- `launch_mac.command` & `launch_windows.bat` — One-click OS launchers.
- `ANDI_RF_3Subject_Recording_Protocol.pdf` — Printable 2-page lab SOP & 3-subject session log sheet.
