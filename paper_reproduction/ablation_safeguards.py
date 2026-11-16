"""
Ablation of ANDI's two input safeguards on real recordings, using the released specialist weights
through models/andi_pipeline.py (no retraining, nothing typed in).

1. Montage check off: NHRN-PD (needs the 32-ch 10-10 montage) is run on 60-s excerpts of all 88 ds004504 recordings
   (19-ch 10-20; AD/FTD/CN, no PD) with missing channels zero-filled, as the original app did.
   Every PD call is a false positive. With the check on, ANDI reports "not applicable".
2. Quality gate off: clean 60-s excerpts (ds004504 -> Neuroformer, ds002778 -> NHRN-PD) are corrupted with
   flatline, 50 Hz and 60 Hz line noise (5x EEG s.d.). We record whether the gate rejects the input and,
   if it were passed on, how far the specialist output moves from its clean-input output.
Output: ablation_safeguards.json
"""
import os, sys, glob, json, importlib.util
import numpy as np, pandas as pd, mne

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
from models.andi_pipeline import _classifier
spec = importlib.util.spec_from_file_location("ad", os.path.join(REPO, "models", "agentic_decision.py"))
ad = importlib.util.module_from_spec(spec); spec.loader.exec_module(ad)
SD = os.path.join(REPO, "sample_data")
rng = np.random.default_rng(42)
out = {}


def gate(x_ct, fs):
    t = ad.extract_telemetry(np.asarray(x_ct).T, fs=fs)
    return int(ad.quality_gate(t))


def load_set(f):
    raw = mne.io.read_raw_eeglab(f, preload=True); raw.pick("eeg"); return raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names


def load_bdf(f):
    raw = mne.io.read_raw_bdf(f, preload=True)
    raw.pick([c for c in raw.ch_names if c != "Status"]); return raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names


# ── 1. montage check ──
print("== 1. NHRN-PD on 19-channel ds004504 (no PD participants) ==", flush=True)
nhrn = _classifier("nhrn_pd")
part = pd.read_csv(os.path.join(SD, "AD_data", "participants.tsv"), sep="\t")
rows = []
for _, r in part.iterrows():
    f = glob.glob(os.path.join(SD, "AD_data", r.participant_id, "eeg", "*.set"))
    if not f:
        continue
    x, fs, ch = load_set(f[0])
    x = x[:, int(10 * fs):int(70 * fs)]                             # 60-s excerpt, as an upload
    on = nhrn.predict(x.astype(np.float32), fs, ch)                 # check on (as deployed)
    nhrn.MIN_CANONICAL = 0
    off = nhrn.predict(x.astype(np.float32), fs, ch)                # check off: zero-filled montage
    nhrn.MIN_CANONICAL = 24
    rows.append({"sid": r.participant_id, "group": r.Group.strip(), "applicable_with_check": bool(on["applicable"]),
                 "pPD_without_check": float(off["class_probabilities"]["Parkinson's Disease"]), "channels_found": off["channels_found"]})
M = pd.DataFrame(rows)
fp = M["pPD_without_check"] >= 0.5
out["montage_check"] = {"n_recordings": int(len(M)), "channels_found": int(M["channels_found"].iloc[0]),
                        "with_check_not_applicable": int((~M["applicable_with_check"]).sum()),
                        "without_check_called_PD": int(fp.sum()), "without_check_false_PD_rate": float(fp.mean()),
                        "without_check_by_group": {g: {"n": int((M.group == g).sum()), "called_PD": int(fp[M.group == g].sum()),
                                                       "median_pPD": float(M.pPD_without_check[M.group == g].median())} for g in "ACF"},
                        "median_pPD": float(M.pPD_without_check.median())}
print(json.dumps(out["montage_check"], indent=1), flush=True)

# ── 2. quality gate ──
print("\n== 2. Quality gate on/off with corrupted real excerpts ==", flush=True)
neuro = _classifier("neuroformer")
pool = []
for _, r in part.iterrows():
    f = glob.glob(os.path.join(SD, "AD_data", r.participant_id, "eeg", "*.set"))
    if f:
        x, fs, ch = load_set(f[0])
        if x.shape[1] > 70 * fs:
            s0 = int(10 * fs); pool.append(("ds004504", neuro, "AD", x[:, s0:s0 + int(60 * fs)], fs, ch))
for f in sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", "*", "*.bdf"))):
    x, fs, ch = load_bdf(f)
    if x.shape[1] > 70 * fs:
        s0 = int(10 * fs); pool.append(("ds002778", nhrn, "Parkinson's Disease", x[:, s0:s0 + int(60 * fs)], fs, ch))


def corrupt(x, fs, kind):
    t = np.arange(x.shape[1]) / fs; sd = x.std()
    if kind == "flatline":
        return rng.normal(0, 1e-4, x.shape)
    return x + 5 * sd * np.sin(2 * np.pi * (50 if kind == "line_50Hz" else 60) * t)


res = []
for ds, clf, dis, x, fs, ch in pool:
    p0 = clf.predict(x.astype(np.float32), fs, ch)
    if not p0.get("applicable"):
        continue
    c0 = float(p0["class_probabilities"][dis]); lab0 = p0["prediction"]
    for kind in ("flatline", "line_50Hz", "line_60Hz"):
        xc = corrupt(x, fs, kind)
        pc = clf.predict(xc.astype(np.float32), fs, ch)
        res.append({"dataset": ds, "artifact": kind, "gate_rejects": 1 - gate(xc, fs), "p_clean": c0,
                    "p_corrupted": float(pc["class_probabilities"][dis]), "label_changed": int(pc["prediction"] != lab0),
                    "disease_call_corrupted": int(float(pc["class_probabilities"][dis]) >= 0.5)})
Q = pd.DataFrame(res)
out["quality_gate"] = {}
for (ds, kind), q in Q.groupby(["dataset", "artifact"]):
    passed = q[q.gate_rejects == 0]
    out["quality_gate"][f"{ds}|{kind}"] = {
        "n": int(len(q)), "gate_rejection_rate": float(q.gate_rejects.mean()),
        "without_gate_output_produced": int(len(q)), "without_gate_label_changed_rate": float(q.label_changed.mean()),
        "without_gate_mean_abs_change_in_p": float((q.p_corrupted - q.p_clean).abs().mean()),
        "without_gate_disease_call_rate": float(q.disease_call_corrupted.mean()),
        "with_gate_inputs_reaching_classifier": int(len(passed)),
        "with_gate_label_changed_among_passed": float(passed.label_changed.mean()) if len(passed) else None}
    v = out["quality_gate"][f"{ds}|{kind}"]
    print(f"  {ds:9s} {kind:10s} n={v['n']:2d} gate rejects {v['gate_rejection_rate']*100:5.1f}% | without gate: label changed "
          f"{v['without_gate_label_changed_rate']*100:5.1f}%, mean |dp| {v['without_gate_mean_abs_change_in_p']:.3f}, disease call {v['without_gate_disease_call_rate']*100:5.1f}%", flush=True)
json.dump(out, open(os.path.join(HERE, "ablation_safeguards.json"), "w"), indent=2)
print("saved ablation_safeguards.json")
