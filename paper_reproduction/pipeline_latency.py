"""
End-to-end local latency of the ANDI pipeline (models/andi_pipeline.run_andi): telemetry, quality gate,
routing, local guideline retrieval, inference of all three released classifiers, CMO synthesis (template).
Cloud services (Bedrock, Pinecone, SageMaker) are not configured here and are excluded.
Model loading is timed separately (one-off at start-up).
"""
import os, sys, glob, time, json
import numpy as np, mne

mne.set_log_level("ERROR"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
from models.andi_pipeline import run_andi, _classifier

t0 = time.perf_counter()
for k in ("nhrn_pd", "neuroformer", "spectra_sz"):
    _classifier(k)
load_s = time.perf_counter() - t0

SD = os.path.join(REPO, "sample_data")
sets = {
    "ds004504 (19 ch, 500 Hz, .set)": (sorted(glob.glob(os.path.join(SD, "AD_data", "sub-0*", "eeg", "*.set")))[:8], "set", "Memory decline, query Alzheimer's disease."),
    "ds002778 (32+8 ch, 512 Hz, .bdf)": (sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", "*", "*.bdf")))[:8], "bdf", "Query Parkinson's disease: resting tremor."),
}
out = {"model_load_s": load_s, "conditions": {}}
for name, (files, ft, note) in sets.items():
    for label, sec in [("60 s", 60), ("full", None)]:
        ts, durs = [], []
        for f in files:
            raw = mne.io.read_raw(f, preload=True); raw.pick("eeg")
            fs = raw.info["sfreq"]; x = raw.get_data().T * 1e6
            if sec:
                x = x[: int(sec * fs)]
            run_andi(x[: int(10 * fs)], fs, raw.ch_names, ft, note)          # warm-up
            for _ in range(2):
                s = time.perf_counter(); run_andi(x, fs, raw.ch_names, ft, note); ts.append(time.perf_counter() - s)
            durs.append(x.shape[0] / fs)
        r = {"n_calls": len(ts), "median_s": float(np.median(ts)), "p95_s": float(np.percentile(ts, 95)),
             "median_recording_s": float(np.median(durs))}
        out["conditions"][f"{name} | {label}"] = r
        print(f"{name:34s} {label:5s} median {r['median_s']:.2f} s, p95 {r['p95_s']:.2f} s (recording median {r['median_recording_s']:.0f} s)", flush=True)
print(f"model loading (one-off): {load_s:.1f} s")
json.dump(out, open(os.path.join(HERE, "pipeline_latency.json"), "w"), indent=2)
