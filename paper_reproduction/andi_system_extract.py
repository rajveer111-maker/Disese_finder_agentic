"""
End-to-end ANDI run with the released specialist weights (NHRN-PD nhrn_best.pt, Neuroformer best_model.h5,
SPECTRA-SZ best_model.pt) through models/andi_pipeline.py, on one 60-s upload per recording from every cohort,
plus corrupted copies of 20% of uploads (true class "Uncertain").
Per upload it stores: the gate decision and telemetry of agentic_decision.py, extra signal-quality measures,
and each specialist's output (or "not applicable"). Resumable: rows are appended to andi_system_raw.jsonl.
5-class targets: HC, PD, AD, SZ (first-episode psychosis counted as SZ), Uncertain. FTD participants are excluded.
"""
import os, sys, glob, json, re
import numpy as np, pandas as pd, mne
from scipy.signal import welch

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
from models.andi_pipeline import _classifier
from models.agentic_decision import extract_telemetry, quality_gate
SD = os.path.join(REPO, "sample_data"); EX = os.path.join(SD, "openneuro_extra")
OUT = os.path.join(HERE, "andi_system_raw.jsonl")
rng = np.random.default_rng(42)
CLF = {k: _classifier(k) for k in ("nhrn_pd", "neuroformer", "spectra_sz")}
DIS = {"nhrn_pd": "Parkinson's Disease", "spectra_sz": "Schizophrenia"}
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["uid"] for l in open(OUT, encoding="utf-8")}


def quality_extras(x, fs):
    """Cheap signal-quality measures the agent can compute (x: channels x samples, microvolts)."""
    f, p = welch(x, fs=fs, nperseg=int(min(x.shape[1], 2 * fs)))
    tot = p[:, (f >= 0.5) & (f <= min(100, fs / 2 - 1))].sum(1) + 1e-12
    band = lambda lo, hi: p[:, (f >= lo) & (f <= hi)].sum(1) / tot
    sd = x.std(1)
    return {"line50": float(np.median(band(48, 52))), "line60": float(np.median(band(58, 62))),
            "hf_share": float(np.median(band(30, min(100, fs / 2 - 1)))),
            "flat_frac": float(np.mean(sd < 0.5)), "clip_frac": float(np.mean(np.abs(x) >= 0.999 * np.abs(x).max(1, keepdims=True))),
            "log_sd_spread": float(np.log10(np.percentile(sd, 90) + 1e-6) - np.log10(np.percentile(sd, 10) + 1e-6))}


def corrupt(x, fs, kind):
    x = x.copy(); C, T = x.shape; t = np.arange(T) / fs; sd = x.std()
    if kind == "flatline":
        return rng.normal(0, 1e-4, x.shape)
    if kind in ("line50", "line60"):
        return x + 5 * sd * np.sin(2 * np.pi * (50 if kind == "line50" else 60) * t)
    if kind == "disconnect":
        idx = rng.choice(C, C // 2, replace=False); x[idx] = rng.normal(0, 1e-4, (len(idx), T)); return x
    if kind == "emg":
        n = np.diff(rng.normal(0, 1, (C, T + 1)), axis=1); return x + 3 * sd * n / n.std()
    if kind == "saturation":
        return np.clip(x, -0.1 * sd, 0.1 * sd)
    raise ValueError(kind)


KINDS = ["flatline", "line50", "line60", "disconnect", "emg", "saturation"]


def process(uid, cohort, sid, label, x, fs, ch, corrupted=None):
    if uid in done:
        return
    tel = extract_telemetry(x.T, fs=fs); g = quality_gate(tel)
    row = {"uid": uid, "cohort": cohort, "sid": f"{cohort.split('_')[0]}:{sid}", "label": label, "corruption": corrupted,
           "fs": fs, "n_ch": int(x.shape[0]), "gate": int(g), "sigma": tel["sigma"], "h_spec": tel["h_spec"],
           "noise_hat": tel["noise_hat"], **quality_extras(x, fs)}
    for k, clf in CLF.items():
        o = clf.predict(x.astype(np.float32), fs, ch)
        row[f"{k}_applicable"] = bool(o.get("applicable"))
        if o.get("applicable"):
            cp = o["class_probabilities"]
            if k == "neuroformer":
                row.update({"nf_AD": cp["AD"], "nf_CN": cp["CN"], "nf_FTD": cp["FTD"]})
            else:
                row[f"{k}_p"] = cp[DIS[k]]
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    done.add(uid)


def excerpt(x, fs, start=10.0, dur=60.0):
    s = int(start * fs) if x.shape[1] > int((start + 20) * fs) else 0
    return x[:, s:s + int(dur * fs)]


def handle(cohort, sid, label, rec, x, fs, ch):
    x = excerpt(x, fs)
    if x.shape[1] < int(10 * fs):
        return
    process(f"{cohort}|{rec}", cohort, sid, label, x, fs, ch)
    if rng.random() < 0.20:                                  # corrupted copy -> true class Uncertain
        kind = KINDS[int(rng.integers(len(KINDS)))]
        process(f"{cohort}|{rec}|{kind}", cohort, sid, "Uncertain", corrupt(x, fs, kind), fs, ch, corrupted=kind)


def eeg(raw):
    raw.pick("eeg"); return raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names


def bids(root, col, lmap, pattern, loader):
    part = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t"); part.columns = [c.strip() for c in part.columns]
    for _, r in part.iterrows():
        lab = lmap.get(str(r[col]).strip())
        if lab:
            for f in sorted(glob.glob(os.path.join(root, r.participant_id, pattern))):
                yield r.participant_id, lab, os.path.basename(f), f


def unm(f):
    raw = mne.io.read_raw(f, preload=True); ev = pd.read_csv(f.replace("_eeg.set", "_events.tsv"), sep="\t")
    e = ev[ev["trial_type"].astype(str).str.startswith("Eyes")]["onset"].astype(float)
    raw.crop(e.min(), min(e.max() + 1, raw.times[-1])); return raw


def fep(f):
    hdr = open(f, encoding="latin-1").read()
    nch = int(re.search(r"NumberOfChannels=(\d+)", hdr).group(1)); npt = int(re.search(r"DataPoints=(\d+)", hdr).group(1))
    fs = 1e6 / float(re.search(r"SamplingInterval=([\d.]+)", hdr).group(1))
    ch = pd.read_csv(f.replace("_eeg.vhdr", "_channels.tsv"), sep="\t"); m = (ch["type"].str.upper() == "EEG").values
    x = np.fromfile(f.replace(".vhdr", ".eeg"), dtype="<f4").reshape(nch, npt)[m].astype(np.float64)
    return x, fs, list(ch["name"][m])


jobs = [("AD_EC", os.path.join(SD, "AD_data"), "Group", {"A": "AD", "C": "HC"}, "eeg/*.set", None),
        ("AD_EO", os.path.join(EX, "ds006036"), "Group", {"A": "AD", "C": "HC"}, "eeg/*.set", None),
        ("PD_Iowa", os.path.join(EX, "ds004584"), "GROUP", {"PD": "PD", "Control": "HC"}, "eeg/*.set", None),
        ("PD_UNM", os.path.join(EX, "ds003490"), "Group", {"PD": "PD", "CTL": "HC"}, "ses-*/eeg/*_eeg.set", unm)]
ONLY_ASZED = bool(os.environ.get("ANDI_ONLY_ASZED"))
if not ONLY_ASZED:
    for cohort, root, col, lmap, pat, loader in jobs:
        n0 = len(done)
        for sid, lab, rec, f in bids(root, col, lmap, pat, loader):
            if f"{cohort}|{rec}" in done:
                continue
            x, fs, ch = eeg(loader(f) if loader else mne.io.read_raw(f, preload=True))
            handle(cohort, sid, lab, rec, x, fs, ch)
        print(f"{cohort}: +{len(done) - n0} uploads", flush=True)
    n0 = len(done)
    for lab, d in [("HC", "HC"), ("PD", "PD")]:
        for f in sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", d, "*.bdf"))):
            raw = mne.io.read_raw_bdf(f, preload=True); raw.pick([c for c in raw.ch_names if c != "Status"])
            handle("PD_UCSD", os.path.basename(f).split("_")[0], lab, os.path.basename(f), raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names)
    print(f"PD_UCSD: +{len(done) - n0} uploads", flush=True)
    n0 = len(done)
    for sid, lab, rec, f in bids(os.path.join(EX, "ds003944"), "type", {"Psychosis": "SZ", "Control": "HC"}, "eeg/*.vhdr", None):
        x, fs, ch = fep(f); handle("SZ_FEP", sid, lab, rec, x, fs, ch)
    print(f"SZ_FEP: +{len(done) - n0} uploads", flush=True)
n0 = len(done)
AZ = os.path.join(SD, "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED", "version_1.1", "node_1")
REST = {"1.1": ["Phase 1.edf", "Phase 3.edf"], "1.2": ["Phase 1.edf", "Phase 4.edf"]}
seen = set()
for sdir in sorted(glob.glob(os.path.join(AZ, "subset_*", "subject_*"))):
    sid = os.path.basename(sdir)
    sess = sorted([d for d in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, d))], key=lambda s: (len(s), s))
    if sid in seen or not sess:
        continue
    seen.add(sid)
    info = dict(l.strip().split("=", 1) for l in open(os.path.join(sdir, "userfile.gnr")) if "=" in l)
    meta = open(os.path.join(sdir, sess[0], "session_info.gnr")).read()
    prot = "1.2" if "Protocol: 1.2" in meta else "1.1"
    # Resting-state phases first (dataloader.PROTOCOL_PHASES), then task phases, concatenated in that order until
    # 70 s are available; resting phases in ASZED are often only a few seconds long.
    files = [os.path.join(sdir, sess[0], n) for n in REST[prot]]
    files += sorted(f for f in glob.glob(os.path.join(sdir, sess[0], "Phase *.edf")) if f not in files)
    parts, fs, ch = [], None, None
    for f in files:
        if not os.path.exists(f):
            continue
        x, fs_, ch_ = eeg(mne.io.read_raw_edf(f, preload=True))
        if fs is None:
            fs, ch = fs_, ch_
        if fs_ != fs or ch_ != ch:
            continue
        parts.append(x)
        if sum(p.shape[1] for p in parts) >= 70 * fs:
            break
    if parts:
        handle("SZ_ASZED", sid, "HC" if info["category"].strip().lower() == "control" else "SZ", f"{sid}/{sess[0]}/rest+tasks",
               np.concatenate(parts, axis=1), fs, ch)
print(f"SZ_ASZED: +{len(done) - n0} uploads; total {len(done)}", flush=True)
