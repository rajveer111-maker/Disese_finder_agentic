"""
EEG features of the exact 764 uploads evaluated in andi_system_*.py, for a monolithic baseline.
The upload loop of andi_system_extract.py is replayed with the same random seed and order (first run: all cohorts
except ASZED; second run: ASZED only, fresh seed), so corrupted uploads are reproduced exactly; this is verified
against the stored telemetry (sigma, H_spec) of every upload.
Features per upload: 19 standard channels, 200 Hz, common-average reference, 5.12-s segments, log relative and
absolute band power (5 bands) and log theta/alpha, beta/alpha ratios per channel, averaged over segments (228).
Output: upload_eeg_features.npz (uid, X)
"""
import os, sys, glob, json, re
import numpy as np, pandas as pd, mne
from fractions import Fraction
from scipy.signal import resample_poly, welch

sys.stdout.reconfigure(encoding="utf-8"); mne.set_log_level("ERROR")
H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(H, ".."))
sys.path.insert(0, REPO)
from models.agentic_decision import extract_telemetry
SD = os.path.join(REPO, "sample_data"); EX = os.path.join(SD, "openneuro_extra")
RAW = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")}
STD19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
ALIAS = {"t7": "t3", "t8": "t4", "p7": "t5", "p8": "t6"}
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
FEAT, VERIFY = {}, []


def eeg_features(x, fs, ch):
    names = {}
    for c in ch:
        s = c.replace("EEG ", "").replace("-LE", "").replace("-REF", "").split("[")[0].strip().lower()
        names.setdefault(ALIAS.get(s, s), c)
    present = np.array([c.lower() in names for c in STD19])
    z = np.stack([x[ch.index(names[c.lower()])] if c.lower() in names else np.zeros(x.shape[1]) for c in STD19])
    fr = Fraction(200 / fs).limit_denominator(1000); z = resample_poly(z, fr.numerator, fr.denominator, axis=1)
    out = []
    for s in range(0, z.shape[1] - 1024 + 1, 1024):
        seg = z[:, s:s + 1024].copy(); seg[present] -= seg[present].mean(0, keepdims=True)
        f, p = welch(seg, fs=200, nperseg=400)
        tot = p[:, (f >= 1) & (f <= 45)].sum(1) + 1e-12
        rel = np.stack([p[:, (f >= lo) & (f < hi)].sum(1) / tot for lo, hi in BANDS], 1)
        ab = np.stack([np.log(p[:, (f >= lo) & (f < hi)].mean(1) + 1e-12) for lo, hi in BANDS], 1)
        v = np.concatenate([np.log(rel + 1e-8).ravel(), ab.ravel(), np.log((rel[:, 1] + 1e-8) / (rel[:, 2] + 1e-8)),
                            np.log((rel[:, 3] + 1e-8) / (rel[:, 2] + 1e-8))])
        miss = np.where(~present)[0]
        for c in miss:
            v[[c * 5 + b for b in range(5)] + [95 + c * 5 + b for b in range(5)] + [190 + c, 209 + c]] = np.nan
        out.append(v)
    return np.nanmean(np.array(out), 0) if out else np.full(228, np.nan)


def corrupt(rng, x, fs, kind):
    x = x.copy(); C, T = x.shape; t = np.arange(T) / fs; sd = x.std()
    if kind == "flatline": return rng.normal(0, 1e-4, x.shape)
    if kind in ("line50", "line60"): return x + 5 * sd * np.sin(2 * np.pi * (50 if kind == "line50" else 60) * t)
    if kind == "disconnect":
        idx = rng.choice(C, C // 2, replace=False); x[idx] = rng.normal(0, 1e-4, (len(idx), T)); return x
    if kind == "emg":
        n = np.diff(rng.normal(0, 1, (C, T + 1)), axis=1); return x + 3 * sd * n / n.std()
    if kind == "saturation": return np.clip(x, -0.1 * sd, 0.1 * sd)


KINDS = ["flatline", "line50", "line60", "disconnect", "emg", "saturation"]


def record(uid, x, fs, ch):
    if uid not in RAW:
        return
    tel = extract_telemetry(x.T, fs=fs); r = RAW[uid]
    VERIFY.append(np.isclose(tel["sigma"], r["sigma"], rtol=1e-6) and np.isclose(tel["h_spec"], r["h_spec"], rtol=1e-6, atol=1e-9))
    FEAT[uid] = eeg_features(x, fs, ch)


def handle(rng, cohort, rec, x, fs, ch):
    s = int(10 * fs) if x.shape[1] > int(30 * fs) else 0
    x = x[:, s:s + int(60 * fs)]
    if x.shape[1] < int(10 * fs):
        return
    record(f"{cohort}|{rec}", x, fs, ch)
    if rng.random() < 0.20:
        kind = KINDS[int(rng.integers(len(KINDS)))]
        record(f"{cohort}|{rec}|{kind}", corrupt(rng, x, fs, kind), fs, ch)


def eeg(raw):
    raw.pick("eeg"); return raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names


def bids(root, col, lmap, pattern):
    part = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t"); part.columns = [c.strip() for c in part.columns]
    for _, r in part.iterrows():
        if lmap.get(str(r[col]).strip()):
            for f in sorted(glob.glob(os.path.join(root, r.participant_id, pattern))):
                yield os.path.basename(f), f


def unm(f):
    raw = mne.io.read_raw(f, preload=True); ev = pd.read_csv(f.replace("_eeg.set", "_events.tsv"), sep="\t")
    e = ev[ev["trial_type"].astype(str).str.startswith("Eyes")]["onset"].astype(float)
    raw.crop(e.min(), min(e.max() + 1, raw.times[-1])); return raw


def fep(f):
    hdr = open(f, encoding="latin-1").read()
    nch = int(re.search(r"NumberOfChannels=(\d+)", hdr).group(1)); npt = int(re.search(r"DataPoints=(\d+)", hdr).group(1))
    fs = 1e6 / float(re.search(r"SamplingInterval=([\d.]+)", hdr).group(1))
    ch = pd.read_csv(f.replace("_eeg.vhdr", "_channels.tsv"), sep="\t"); m = (ch["type"].str.upper() == "EEG").values
    return np.fromfile(f.replace(".vhdr", ".eeg"), dtype="<f4").reshape(nch, npt)[m].astype(np.float64), fs, list(ch["name"][m])


# ── run 1: replay of the first extraction (all cohorts except ASZED) ──
rng = np.random.default_rng(42)
for cohort, root, col, lmap, pat, loader in [
        ("AD_EC", os.path.join(SD, "AD_data"), "Group", {"A": "AD", "C": "HC"}, "eeg/*.set", None),
        ("AD_EO", os.path.join(EX, "ds006036"), "Group", {"A": "AD", "C": "HC"}, "eeg/*.set", None),
        ("PD_Iowa", os.path.join(EX, "ds004584"), "GROUP", {"PD": "PD", "Control": "HC"}, "eeg/*.set", None),
        ("PD_UNM", os.path.join(EX, "ds003490"), "Group", {"PD": "PD", "CTL": "HC"}, "ses-*/eeg/*_eeg.set", unm)]:
    for rec, f in bids(root, col, lmap, pat):
        handle(rng, cohort, rec, *eeg(loader(f) if loader else mne.io.read_raw(f, preload=True)))
    print(cohort, len(FEAT), "verified so far:", all(VERIFY), flush=True)
for d in ["HC", "PD"]:
    for f in sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", d, "*.bdf"))):
        raw = mne.io.read_raw_bdf(f, preload=True); raw.pick([c for c in raw.ch_names if c != "Status"])
        handle(rng, "PD_UCSD", os.path.basename(f), raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names)
print("PD_UCSD", len(FEAT), "verified so far:", all(VERIFY), flush=True)
for rec, f in bids(os.path.join(EX, "ds003944"), "type", {"Psychosis": "SZ", "Control": "HC"}, "eeg/*.vhdr"):
    handle(rng, "SZ_FEP", rec, *fep(f))
print("SZ_FEP", len(FEAT), "verified so far:", all(VERIFY), flush=True)
# ── run 2: ASZED only, fresh seed (as in the ASZED re-extraction) ──
rng = np.random.default_rng(42)
AZ = os.path.join(SD, "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED", "version_1.1", "node_1")
REST = {"1.1": ["Phase 1.edf", "Phase 3.edf"], "1.2": ["Phase 1.edf", "Phase 4.edf"]}; seen = set()
for sdir in sorted(glob.glob(os.path.join(AZ, "subset_*", "subject_*"))):
    sid = os.path.basename(sdir)
    sess = sorted([d for d in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, d))], key=lambda s: (len(s), s))
    if sid in seen or not sess:
        continue
    seen.add(sid)
    meta = open(os.path.join(sdir, sess[0], "session_info.gnr")).read(); prot = "1.2" if "Protocol: 1.2" in meta else "1.1"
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
        handle(rng, "SZ_ASZED", f"{sid}/{sess[0]}/rest+tasks", np.concatenate(parts, axis=1), fs, ch)
print(f"total {len(FEAT)} uploads of {sum(1 for u in RAW)}; all corrupted copies and telemetry reproduced exactly: {all(VERIFY)}", flush=True)
uids = sorted(FEAT)
np.savez(os.path.join(H, "upload_eeg_features.npz"), uid=np.array(uids), X=np.vstack([FEAT[u] for u in uids]), verified=all(VERIFY))
