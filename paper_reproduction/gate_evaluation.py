"""
Evaluation of the ANDI telemetry quality gate Phi(t) = I(sigma > 0.01) * I(H_spec >= 0.22),
using the unmodified functions in models/agentic_decision.py.

A. False rejection on real clinical EEG (all real recordings available locally), two ways:
   - "as deployed": data exactly as app.py/api.py pass it (MNE get_data() in volts for EDF/BDF/SET,
     CSV values as stored), fs left at the default 250 Hz (decide_model is called without fs)
   - "corrected": data in microvolts and the true sampling rate
B. Detection rate per artifact type on real clean 60-s excerpts (microvolts, true fs), at graded severities.
   Clean excerpts come from ds004504 (CN + AD) and ds002778 (HC + PD).
Reported separately from any diagnostic metric.
"""
import os, sys, glob, json, zipfile, importlib.util
import numpy as np, pandas as pd, mne

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
spec = importlib.util.spec_from_file_location("ad", os.path.join(ROOT, "models", "agentic_decision.py"))
ad = importlib.util.module_from_spec(spec); spec.loader.exec_module(ad)
SD = os.path.join(ROOT, "sample_data")
rng = np.random.default_rng(42)


def gate(x_ch_by_t, fs):
    t = ad.extract_telemetry(np.asarray(x_ch_by_t).T, fs=fs)   # app passes (samples, channels)
    return ad.quality_gate(t), t["sigma"], t["h_spec"]


# ---------- A. real recordings ----------
recs = []  # (dataset, label, loader) ; loader returns (x_volts_or_native, fs, native_unit_is_volts)
part = pd.read_csv(os.path.join(SD, "AD_data", "participants.tsv"), sep="\t")
for _, r in part.iterrows():
    f = glob.glob(os.path.join(SD, "AD_data", r.participant_id, "eeg", "*.set"))
    if f:
        recs.append(("ds004504", r.Group.strip(), "set", f[0]))
for f in sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", "*", "*.bdf"))):
    recs.append(("ds002778", os.path.basename(os.path.dirname(f)), "bdf", f))
aszed = os.path.join(SD, "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED", "version_1.1", "node_1")
for s in sorted(glob.glob(os.path.join(aszed, "subset_*", "subject_*", "1", "Phase 2.edf"))):
    recs.append(("ASZED", "-", "edf", s))


def load(kind, f):
    if kind == "set":
        raw = mne.io.read_raw_eeglab(f, preload=True); raw.pick("eeg")
    elif kind == "bdf":
        raw = mne.io.read_raw_bdf(f, preload=True); raw.pick([c for c in raw.ch_names if not c.startswith(("EXG", "Status"))])
    else:
        raw = mne.io.read_raw_edf(f, preload=True); raw.pick([c for c in raw.ch_names if c.split("[")[0] in
                                                               ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]] or None)
    return raw.get_data(), raw.info["sfreq"]


rows = []
clean_pool = []
for ds, lab, kind, f in recs:
    x, fs = load(kind, f)
    g_dep, s_dep, h_dep = gate(x, 250.0)                 # as deployed: volts, fs=250
    g_cor, s_cor, h_cor = gate(x * 1e6, fs)              # corrected: microvolts, true fs
    rows.append({"dataset": ds, "label": lab, "fs": fs, "dur_s": x.shape[1] / fs, "deployed_pass": g_dep, "deployed_sigma": s_dep,
                 "corrected_pass": g_cor, "corrected_sigma": s_cor, "corrected_hspec": h_cor})
    if ds in ("ds004504", "ds002778") and x.shape[1] > 70 * fs:
        s0 = int(10 * fs); clean_pool.append((x[:, s0:s0 + int(60 * fs)] * 1e6, fs))
z = zipfile.ZipFile(os.path.join(SD, "SZ_data", "archive.zip"))
for n in sorted(n for n in z.namelist() if n.endswith(".csv")):
    df = pd.read_csv(z.open(n), header=None, nrows=3072 * 20)
    x = df.iloc[:, 4:68].values.T.astype(float)            # stored in microvolts
    g_dep, s_dep, _ = gate(x, 250.0); g_cor, s_cor, h_cor = gate(x, 1024.0)
    rows.append({"dataset": "button-tone", "label": "SZ" if "/SZ/" in n else "HC", "fs": 1024.0, "dur_s": x.shape[1] / 1024,
                 "deployed_pass": g_dep, "deployed_sigma": s_dep, "corrected_pass": g_cor, "corrected_sigma": s_cor, "corrected_hspec": h_cor})
R = pd.DataFrame(rows)
A = R.groupby("dataset").agg(n=("dataset", "size"), deployed_false_reject=("deployed_pass", lambda v: float(1 - v.mean())),
                             corrected_false_reject=("corrected_pass", lambda v: float(1 - v.mean())),
                             median_sigma_deployed=("deployed_sigma", "median"), min_hspec_corrected=("corrected_hspec", "min"),
                             median_hspec_corrected=("corrected_hspec", "median"))
print("A. False rejection of real clinical recordings\n", A.round(4).to_string(), flush=True)

# ---------- B. artifact detection on real clean excerpts ----------
def corrupt(x, fs, kind, sev):
    x = x.copy(); C, T = x.shape; t = np.arange(T) / fs; sd = x.std()
    if kind == "flatline_all":       return np.zeros_like(x) + rng.normal(0, 1e-4, x.shape)
    if kind == "flatline_channels":  # fraction of channels disconnected
        idx = rng.choice(C, int(round(sev * C)), replace=False); x[idx] = rng.normal(0, 1e-4, (len(idx), T)); return x
    if kind == "line_noise_50Hz":    return x + sev * sd * np.sin(2 * np.pi * 50 * t)
    if kind == "emg_broadband":      # 20-100 Hz-ish muscle noise via differenced white noise
        n = np.diff(rng.normal(0, 1, (C, T + 1)), axis=1); return x + sev * sd * n / n.std()
    if kind == "eye_blinks":         # 1 Hz-wide blink transients on frontal-ish first 4 channels
        b = np.zeros(T)
        for c0 in rng.choice(T - int(0.4 * fs), int(T / fs / 3)):
            b[c0:c0 + int(0.4 * fs)] += np.hanning(int(0.4 * fs))
        x[:4] += sev * sd * b; return x
    if kind == "saturation":         return np.clip(x, -sev * sd, sev * sd)
    if kind == "electrode_pops":
        for c0 in rng.choice(T - 50, 20): x[rng.integers(C), c0:c0 + 50] += sev * sd
        return x
    raise ValueError(kind)


TESTS = [("flatline_all", [1]), ("flatline_channels", [0.25, 0.5, 0.9]), ("line_noise_50Hz", [1, 5, 20]),
         ("emg_broadband", [1, 3, 10]), ("eye_blinks", [3, 10, 30]), ("saturation", [0.5, 0.1]), ("electrode_pops", [10, 50])]
B = []
clean_pass = np.mean([gate(x, fs)[0] for x, fs in clean_pool])
for kind, sevs in TESTS:
    for sev in sevs:
        det = np.mean([1 - gate(corrupt(x, fs, kind, sev), fs)[0] for x, fs in clean_pool])
        B.append({"artifact": kind, "severity": sev, "n": len(clean_pool), "detection_rate": float(det)})
B = pd.DataFrame(B)
print(f"\nB. Artifact detection on {len(clean_pool)} real clean 60-s excerpts (clean pass rate {clean_pass:.3f})\n", B.to_string(), flush=True)
json.dump({"false_rejection": A.reset_index().to_dict("records"), "clean_excerpt_pass_rate": float(clean_pass),
           "artifact_detection": B.to_dict("records")}, open(os.path.join(HERE, "gate_evaluation.json"), "w"), indent=2)
R.to_csv(os.path.join(HERE, "gate_per_recording.csv"), index=False)
