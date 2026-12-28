"""
ANDI-RF 3-Subject Real-Time Stimulus & Cue Controller (g.tec EEG + USRP B210 RF)
================================================================================
Zero extra dependencies (uses built-in tkinter, winsound, csv, time).
Displays big high-contrast on-screen prompts + audible beeps (so subjects can
keep eyes closed during Phase 1) and automatically logs exact wall-clock and
elapsed timestamps to CSV for millisecond alignment with g.tec .mat & USRP .h5.

Run:
    python EMBC_2027_BioView_Agent/run_3sub_stimulus_cue.py
"""
import csv
import os
import sys
import subprocess
import time
import threading
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import winsound
except ImportError:
    winsound = None

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session_logs")
os.makedirs(LOG_DIR, exist_ok=True)


def beep(freq=880, dur_ms=180, spoken=None):
    """Cross-platform audio cue: Windows winsound, macOS afplay + optional say, or terminal bell."""
    def _play():
        if winsound is not None:
            winsound.Beep(int(freq), int(dur_ms))
        elif sys.platform == "darwin":
            snd = "/System/Library/Sounds/Ping.aiff" if freq >= 950 else "/System/Library/Sounds/Glass.aiff"
            if os.path.exists(snd):
                subprocess.run(["afplay", snd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if spoken:
                subprocess.run(["say", "-r", "195", spoken], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            print("\a", end="", flush=True)
    threading.Thread(target=_play, daemon=True).start()


def build_protocol(include_bp_phase=True):
    """Return list of (phase_code, title, instruction, duration_s, bg_color, beep_freq, expected_state)."""
    steps = [
        ("PREP", "GET READY — START EEG & USRP NOW",
         "Press Record on g.tec (.mat) and USRP B210 (.h5).\nSit still and prepare for Sync Tap at t = 5 s.",
         5, "#1E293B", 660, "PREP"),
        ("SYNC_TAP", "SYNC MARKER — CLAP / HAND-TAP ONCE NOW!",
         "Perform ONE sharp hand-tap/clap near the RF antenna,\nthen immediately relax and CLOSE YOUR EYES.",
         3, "#B91C1C", 1320, "SYNC"),
        ("PHASE1_EC_REST", "PHASE 1: EYES-CLOSED QUIET REST",
         "Keep EYES CLOSED. Sit completely still.\nBreathe normally. No talking or jaw clenching.",
         52, "#1B365D", 520, "CLEAN_HC"),

        # Phase 2: 3 Controlled Motion / Artifact Bursts (60 s total)
        ("PHASE2_STILL_0", "PHASE 2: STAY STILL (PREPARE FOR MOTION)",
         "Open eyes softly. Stay completely still for 5 seconds...",
         5, "#334155", 660, "CLEAN_HC"),
        ("PHASE2_BURST1", "MOTION BURST 1: HEAD TURN + SHOULDER SHIFT",
         "Gently turn head left/right & shift shoulders continuously!",
         10, "#B83A3A", 1100, "MOTION_ARTIFACT"),
        ("PHASE2_STILL_1", "STILL PAUSE 1",
         "STOP moving. Sit completely still and relaxed.",
         10, "#334155", 520, "CLEAN_HC"),
        ("PHASE2_BURST2", "MOTION BURST 2: ARM RAISE + JAW CLENCH",
         "Raise/lower forearm gently & clench jaw lightly!",
         10, "#B83A3A", 1100, "MOTION_ARTIFACT"),
        ("PHASE2_STILL_2", "STILL PAUSE 2",
         "STOP moving. Sit completely still and relaxed.",
         10, "#334155", 520, "CLEAN_HC"),
        ("PHASE2_BURST3", "MOTION BURST 3: BRISK BLINK + TORSO LEAN",
         "Blink rapidly & lean torso slightly forward/back!",
         10, "#B83A3A", 1100, "MOTION_ARTIFACT"),
        ("PHASE2_STILL_3", "STILL PAUSE 3",
         "STOP moving. Return to calm resting posture.",
         5, "#334155", 520, "CLEAN_HC"),

        # Phase 3: Eyes-Open Quiet Recovery (60 s)
        ("PHASE3_EO_RECOVERY", "PHASE 3: EYES-OPEN QUIET RECOVERY",
         "Keep EYES OPEN, gaze calmly at the center '+'.\nSit completely still and breathe naturally.",
         60, "#0D7A6F", 740, "CLEAN_HC"),
    ]
    if include_bp_phase:
        steps += [
            ("PHASE4_BP_INFLATE", "PHASE 4: CUFF BP — INFLATE CUFF NOW",
             "Operator: Inflate brachial BP cuff smoothly.\nSubject: Keep arm still & relaxed.",
             18, "#C26D1F", 980, "BP_INFLATE"),
            ("PHASE4_BP_DEFLATE", "PHASE 4: CUFF BP — SMOOTH DEFLATION",
             "Operator: Deflate cuff steadily (2-3 mmHg/s).\nSubject: Remain completely still for Korotkoff RF.",
             42, "#9A3412", 620, "BP_DEFLATE"),
        ]
    return steps


class StimulusApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ANDI-RF Real-Time Stimulus & Event Logger (g.tec EEG + USRP B210)")
        self.root.geometry("980x640")
        self.root.configure(bg="#0F172A")

        self.running = False
        self.t0 = None
        self.events = []
        self.steps = []
        self.step_idx = 0
        self.step_end_t = 0.0
        self.log_path = None

        self._build_ui()

    def _build_ui(self):
        # Top control bar
        top = tk.Frame(self.root, bg="#1E293B", padx=12, pady=8)
        top.pack(fill="x")

        tk.Label(top, text="Subject ID:", fg="#E2E8F0", bg="#1E293B", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.sub_var = tk.StringVar(value="HC_01")
        tk.Entry(top, textvariable=self.sub_var, width=9, font=("Segoe UI", 10)).pack(side="left", padx=(4, 12))

        tk.Label(top, text="Ref HR (BPM):", fg="#E2E8F0", bg="#1E293B", font=("Segoe UI", 10)).pack(side="left")
        self.hr_var = tk.StringVar(value="")
        tk.Entry(top, textvariable=self.hr_var, width=6, font=("Segoe UI", 10)).pack(side="left", padx=(4, 12))

        tk.Label(top, text="Ref BP (mmHg):", fg="#E2E8F0", bg="#1E293B", font=("Segoe UI", 10)).pack(side="left")
        self.bp_var = tk.StringVar(value="")
        tk.Entry(top, textvariable=self.bp_var, width=9, font=("Segoe UI", 10)).pack(side="left", padx=(4, 12))

        self.bp_phase_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top, text="Include Phase 4 (Cuff BP)", variable=self.bp_phase_var,
            fg="#E2E8F0", bg="#1E293B", selectcolor="#0F172A", activebackground="#1E293B",
            activeforeground="#FFFFFF", font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(4, 12))

        self.btn_start = tk.Button(
            top, text="START SESSION", command=self.start_session,
            bg="#10B981", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), padx=14, pady=3, relief="flat"
        )
        self.btn_start.pack(side="right", padx=4)

        self.btn_stop = tk.Button(
            top, text="STOP", command=self.stop_session,
            bg="#EF4444", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), padx=12, pady=3, relief="flat", state="disabled"
        )
        self.btn_stop.pack(side="right", padx=4)

        # Main stimulus display canvas
        self.stage = tk.Frame(self.root, bg="#0F172A")
        self.stage.pack(fill="both", expand=True)

        self.lbl_phase = tk.Label(
            self.stage, text="READY FOR 3-SUBJECT DUAL-HARDWARE RECORDING",
            fg="#FFFFFF", bg="#0F172A", font=("Segoe UI", 24, "bold"), wraplength=900, justify="center"
        )
        self.lbl_phase.pack(pady=(55, 16))

        self.lbl_fixation = tk.Label(
            self.stage, text="+", fg="#94A3B8", bg="#0F172A", font=("Segoe UI", 58, "bold")
        )
        self.lbl_fixation.pack(pady=4)

        self.lbl_instr = tk.Label(
            self.stage,
            text="1. Set Subject ID (HC_01 / HC_02 / HC_03) and reference HR/BP above.\n"
                 "2. Prepare g.tec (.mat) & USRP B210 (.h5) recorders.\n"
                 "3. Click START SESSION — follow on-screen & audio beep cues.\n"
                 "Exact event timestamps are auto-saved to session_logs/*.csv.",
            fg="#E2E8F0", bg="#0F172A", font=("Segoe UI", 15), wraplength=880, justify="center"
        )
        self.lbl_instr.pack(pady=14)

        self.lbl_timer = tk.Label(
            self.stage, text="00:00", fg="#F8FAFC", bg="#0F172A", font=("Consolas", 42, "bold")
        )
        self.lbl_timer.pack(pady=(12, 8))

        self.lbl_status = tk.Label(
            self.stage, text="Idle — Waiting to start", fg="#CBD5E1", bg="#0F172A", font=("Segoe UI", 11)
        )
        self.lbl_status.pack(side="bottom", pady=14)

    def _set_bg(self, color):
        self.stage.configure(bg=color)
        for w in (self.lbl_phase, self.lbl_fixation, self.lbl_instr, self.lbl_timer, self.lbl_status):
            w.configure(bg=color)

    def start_session(self):
        sub_id = self.sub_var.get().strip() or "HC_01"
        self.steps = build_protocol(include_bp_phase=self.bp_phase_var.get())
        self.events = []
        self.running = True
        self.t0 = time.perf_counter()
        self.wall_start = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(LOG_DIR, f"{sub_id}_{self.wall_start}_events.csv")

        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.step_idx = -1
        self._advance_step()

    def _advance_step(self):
        if not self.running:
            return
        self.step_idx += 1
        if self.step_idx >= len(self.steps):
            self._finish_session()
            return

        code, title, instr, dur, bg, freq, exp_state = self.steps[self.step_idx]
        now_perf = time.perf_counter()
        elapsed = now_perf - self.t0
        self.step_end_t = now_perf + dur

        self.events.append({
            "subject_id": self.sub_var.get().strip() or "HC_01",
            "ref_hr_bpm": self.hr_var.get().strip(),
            "ref_bp_mmhg": self.bp_var.get().strip(),
            "wall_clock_iso": datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_start_s": round(elapsed, 3),
            "duration_s": dur,
            "phase_code": code,
            "expected_state": exp_state,
            "title": title,
        })

        self._set_bg(bg)
        self.lbl_phase.configure(text=title)
        self.lbl_instr.configure(text=instr)
        self.lbl_fixation.configure(text="+" if "RECOVERY" in code else ("!" if "BURST" in code or "SYNC" in code else "●"))
        beep(freq, 260 if "SYNC" in code or "BURST" in code else 160)
        self._tick()

    def _tick(self):
        if not self.running:
            return
        now_perf = time.perf_counter()
        rem = self.step_end_t - now_perf
        total_elapsed = now_perf - self.t0
        if rem <= 0:
            self._advance_step()
            return

        self.lbl_timer.configure(text=f"{int(rem + 0.99):02d} s")
        self.lbl_status.configure(
            text=f"Step {self.step_idx + 1}/{len(self.steps)}  |  Total Elapsed: {total_elapsed:05.1f} s  |  Log: {os.path.basename(self.log_path)}"
        )
        self.root.after(100, self._tick)

    def _save_csv(self):
        if not self.events or not self.log_path:
            return
        fieldnames = [
            "subject_id", "ref_hr_bpm", "ref_bp_mmhg", "wall_clock_iso",
            "elapsed_start_s", "duration_s", "phase_code", "expected_state", "title"
        ]
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.events)

    def _finish_session(self):
        self.running = False
        self._save_csv()
        beep(880, 150)
        self._set_bg("#065F46")
        self.lbl_phase.configure(text="SESSION COMPLETE — STOP EEG & USRP RECORDERS!")
        self.lbl_fixation.configure(text="✓")
        self.lbl_instr.configure(text=f"Event timestamps saved automatically to:\n{self.log_path}")
        self.lbl_timer.configure(text="DONE")
        self.lbl_status.configure(text="Ready for next subject (update Subject ID above).")
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def stop_session(self):
        if self.running:
            self.running = False
            self._save_csv()
            self._set_bg("#1E293B")
            self.lbl_phase.configure(text="SESSION STOPPED EARLY")
            self.lbl_instr.configure(text=f"Partial event log saved to:\n{self.log_path}")
            self.lbl_timer.configure(text="--")
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    app = StimulusApp(root)
    root.mainloop()
