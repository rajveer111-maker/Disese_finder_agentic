"""End-to-end test of the updated ANDI pipeline (run_andi with the five-class arbiter) on real uploads.
Checks: output keys, report line, live features == stored evaluation features for the same upload, and that a
60 Hz-corrupted upload (which passes the gate) is recognised as Uncertain."""
import os, sys, json, glob
import numpy as np, pandas as pd, mne

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(H, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
from models.andi_pipeline import run_andi, arbiter_features, signal_quality
from models.agentic_decision import extract_telemetry, quality_gate

RAW = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")}
SD = os.path.join(REPO, "sample_data"); EX = os.path.join(SD, "openneuro_extra")
fails = 0


def excerpt(x, fs):
    s = int(10 * fs) if x.shape[1] > int(30 * fs) else 0
    return x[:, s:s + int(60 * fs)]


cases = [("AD_EC", "AD", os.path.join(SD, "AD_data", "sub-001", "eeg", "sub-001_task-eyesclosed_eeg.set")),
         ("AD_EC", "HC", os.path.join(SD, "AD_data", "sub-037", "eeg", "sub-037_task-eyesclosed_eeg.set")),
         ("PD_Iowa", "PD", glob.glob(os.path.join(EX, "ds004584", "sub-001", "eeg", "*.set"))[0])]
for cohort, label, f in cases:
    raw = mne.io.read_raw(f, preload=True); raw.pick("eeg")
    fs = raw.info["sfreq"]; x = excerpt(raw.get_data() * 1e6, fs)
    for corrupt in (None, "line60"):
        xx = x if corrupt is None else x + 5 * x.std() * np.sin(2 * np.pi * 60 * np.arange(x.shape[1]) / fs)
        out = run_andi(xx.T, fs, raw.ch_names, "set", "")
        five = out["five_class"]
        ok_keys = {"decision", "method", "confidence", "probabilities", "rule_decision"} <= set(five)
        ok_report = "Five-class decision:" in out["report"]
        truth = "Uncertain" if corrupt else label
        line = f"{cohort} {os.path.basename(f)[:7]} {corrupt or 'clean':6s} -> {five['decision']:9s} (conf {five['confidence']:.2f}, rules {five['rule_decision']}) truth {truth}"
        if corrupt is None:   # compare live features with the stored evaluation record of the same upload
            rec = RAW.get(f"{cohort}|{os.path.basename(f)}")
            tel = extract_telemetry(xx.T, fs=fs)
            live = {"gate": quality_gate(tel), "sigma": tel["sigma"], "h_spec": tel["h_spec"], "noise_hat": tel["noise_hat"], "n_ch": xx.shape[0],
                    **signal_quality(xx, fs), **{k: rec.get(k) for k in rec if k.endswith(("_applicable", "_p")) or k.startswith("nf_")}}
            same = rec is not None and np.allclose(arbiter_features(live), arbiter_features(rec), rtol=1e-5, atol=1e-6)
            line += f" | features match evaluation: {same}"
            fails += 0 if same else 1
        fails += 0 if (ok_keys and ok_report) else 1
        if corrupt:
            fails += 0 if five["decision"] == "Uncertain" else 1
        print(line)
print("\n" + ("ALL PIPELINE CHECKS PASSED" if not fails else f"{fails} CHECK(S) FAILED"))
print("\nSample report:\n" + out["report"])
sys.exit(1 if fails else 0)
