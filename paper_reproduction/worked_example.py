"""Worked example of the routing utility (Table I), computed with the code's own sub-rules
(models/agentic_decision.py: _r1.._r4, W1..W4, extract_telemetry, quality_gate) on one real 19-channel EDF upload
from ASZED (SZ patient) with a schizophrenia referral note, and on a copy degraded by 50 Hz line noise.
Output: worked_example.json"""
import os, sys, glob, json
import numpy as np, mne

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(H, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
import models.agentic_decision as ad

AZ = os.path.join(REPO, "sample_data", "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED", "version_1.1", "node_1")
NOTE = "First-episode psychosis with auditory hallucinations."
f = None
for sdir in sorted(glob.glob(os.path.join(AZ, "subset_1", "subject_*"))):
    info = dict(l.strip().split("=", 1) for l in open(os.path.join(sdir, "userfile.gnr")) if "=" in l)
    cand = sorted(glob.glob(os.path.join(sdir, "1", "Phase 2.edf")))
    if info["category"].strip() == "Patient" and cand:
        f = cand[0]; break
raw = mne.io.read_raw_edf(f, preload=True)
keep = [c for c in raw.ch_names if c.replace("EEG ", "").split("-")[0].split("[")[0].strip().lower() in
        {"fp1", "fp2", "f3", "f4", "c3", "c4", "p3", "p4", "o1", "o2", "f7", "f8", "t3", "t4", "t5", "t6", "fz", "cz", "pz"}]
raw.pick(keep); fs = raw.info["sfreq"]; x = raw.get_data() * 1e6
x = x[:, :int(60 * fs)]
out = {"file": os.path.relpath(f, REPO), "fs": fs, "n_channels": int(x.shape[0]), "note": NOTE, "rows": {}}
NAMES = {ad.M_HC: "Healthy baseline", ad.M_PD: "PD (NHRN-PD)", ad.M_AD: "AD (Neuroformer)", ad.M_SZ: "SZ (SPECTRA-SZ)"}
for tag, data in [("valid", x), ("degraded_50Hz", x + 5 * x.std() * np.sin(2 * np.pi * 50 * np.arange(x.shape[1]) / fs))]:
    tel = ad.extract_telemetry(data.T, fs=fs); gate = ad.quality_gate(tel)
    rows = {}
    for m in [ad.M_HC, ad.M_PD, ad.M_AD, ad.M_SZ]:
        r = [ad._r1(m, "edf"), ad._r2(m, tel["c_active"]), ad._r3(m, NOTE), ad._r4(tel["h_spec"], tel["c_active"])]
        w = [ad.W1, ad.W2, ad.W3, ad.W4]
        rows[NAMES[m]] = {"wR": [round(a * b, 3) for a, b in zip(w, r)], "U": round(sum(a * b for a, b in zip(w, r)), 3)}
    out["rows"][tag] = {"h_spec": round(tel["h_spec"], 3), "sigma": round(tel["sigma"], 2), "c_active": tel["c_active"], "gate": int(gate), "targets": rows}
    print(tag, "H_spec", round(tel["h_spec"], 3), "c_active", tel["c_active"], "gate", gate)
    for k, v in rows.items():
        print(f"   {k:20s} {v['wR']}  U={v['U']}")
json.dump(out, open(os.path.join(H, "worked_example.json"), "w"), indent=2)
print("file:", out["file"])
