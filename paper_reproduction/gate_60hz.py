"""60 Hz line-noise detection by the gate on the same 134 clean 60-s excerpts as gate_evaluation.py
(ds004504 and ds002778 recordings longer than 70 s; excerpt from 10 s; microvolts; true fs), at 1x, 5x, 20x EEG s.d.
Output: added to gate_evaluation.json under artifact 'line_noise_60Hz'."""
import os, sys, glob, json, importlib.util
import numpy as np, pandas as pd, mne

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
spec = importlib.util.spec_from_file_location("ad", os.path.join(ROOT, "models", "agentic_decision.py"))
ad = importlib.util.module_from_spec(spec); spec.loader.exec_module(ad)
SD = os.path.join(ROOT, "sample_data")
pool = []
part = pd.read_csv(os.path.join(SD, "AD_data", "participants.tsv"), sep="\t")
for _, r in part.iterrows():
    f = glob.glob(os.path.join(SD, "AD_data", r.participant_id, "eeg", "*.set"))
    if f:
        raw = mne.io.read_raw_eeglab(f[0], preload=True); raw.pick("eeg"); x, fs = raw.get_data(), raw.info["sfreq"]
        if x.shape[1] > 70 * fs: pool.append((x[:, int(10 * fs):int(70 * fs)] * 1e6, fs))
for f in sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", "*", "*.bdf"))):
    raw = mne.io.read_raw_bdf(f, preload=True); raw.pick([c for c in raw.ch_names if not c.startswith(("EXG", "Status"))])
    x, fs = raw.get_data(), raw.info["sfreq"]
    if x.shape[1] > 70 * fs: pool.append((x[:, int(10 * fs):int(70 * fs)] * 1e6, fs))
gate = lambda x, fs: ad.quality_gate(ad.extract_telemetry(x.T, fs=fs))
print("clean excerpts:", len(pool), "clean pass rate:", np.mean([gate(x, fs) for x, fs in pool]))
G = json.load(open(os.path.join(HERE, "gate_evaluation.json")))
G["artifact_detection"] = [d for d in G["artifact_detection"] if d["artifact"] != "line_noise_60Hz"]
for sev in (1, 5, 20):
    det = np.mean([1 - gate(x + sev * x.std() * np.sin(2 * np.pi * 60 * np.arange(x.shape[1]) / fs), fs) for x, fs in pool])
    G["artifact_detection"].append({"artifact": "line_noise_60Hz", "severity": sev, "n": len(pool), "detection_rate": float(det)})
    print(f"60 Hz x{sev}: detection {det*100:.1f}%")
json.dump(G, open(os.path.join(HERE, "gate_evaluation.json"), "w"), indent=2)
