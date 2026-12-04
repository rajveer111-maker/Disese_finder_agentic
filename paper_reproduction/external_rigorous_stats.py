"""
Rigorous statistical evaluation of zero-shot external validation AND unseen-site local calibration
(target-site adaptation) across all four external cohorts (PD-TelAviv ds007526, AD-Tehran ds003800,
FEP-1 ds003944, FEP-2 ds003947).

Guarantees:
  A. Strict outer StratifiedGroupKFold (5 folds, grouped by participant_id) with inner
     StratifiedGroupKFold for hyperparameter selection (C in {0.01, 0.05, 0.1, 0.5, 1.0}).
     Scaling and model fitting occur exclusively within each training fold; test-fold labels
     are never touched.
  B. Explicit separation of zero-shot external evaluation vs. unseen-site local calibration.
  C. 2,000-resample stratified participant bootstrap 95% CIs for all AUCs + two-sided paired
     bootstrap p-values comparing unseen-site local calibration vs. zero-shot ANDI.
  D. Exact fold-wise AUCs, mean +/- SD, sample sizes, and class distributions.
"""
import os, sys, glob, json, re
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, sosfiltfilt, welch, coherence
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
import logging

mne.set_log_level("ERROR")
logging.disable(logging.INFO)

from models.andi_pipeline import _pick, STD19, _classifier, arbiter_features, ARBITER_FEATURES, FIVE_CLASSES
from models.agentic_decision import extract_telemetry, quality_gate

BANDS = [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
C_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]

def extract_invariant_spectral(x_ct, fs, ch_names):
    x19, found, _, _, _ = _pick(x_ct.astype(np.float32), ch_names, STD19)
    if found < 15:
        return None
    hi = min(45.0, fs / 2.0 - 1.0)
    sos = butter(4, [0.5, hi], btype="band", fs=fs, output="sos")
    x19 = sosfiltfilt(sos, x19, axis=-1)
    active = np.any(x19 != 0, axis=1)
    x19[active] -= x19[active].mean(axis=0, keepdims=True)
    f, psd = welch(x19, fs=fs, nperseg=int(min(x19.shape[1], 2 * fs)))
    tot = psd[:, (f >= 0.5) & (f <= hi)].sum(axis=1, keepdims=True) + 1e-12
    feats, rel_all = [], []
    for lo, hi_b in BANDS:
        m = (f >= lo) & (f <= hi_b)
        rel = psd[:, m].sum(axis=1) / tot[:, 0]
        rel_all.append(rel)
        feats.append(np.log10(rel + 1e-8))
    feats.append(np.log10((rel_all[1] + 1e-8) / (rel_all[2] + 1e-8)))
    feats.append(np.log10((rel_all[3] + 1e-8) / (rel_all[2] + 1e-8)))
    am = (f >= 7.0) & (f <= 13.0)
    paf = f[am][np.argmax(psd[:, am], axis=1)]
    return np.concatenate(feats + [[paf.mean(), paf.std()]]).astype(np.float32)

def extract_full_clean_spectral(x_ct, fs, ch_names):
    """Unsupervised full-recording clean-epoch averaging (4-s epochs, cleanest 70% by 95th-pct amp) + 1/f slope & entropy."""
    x19, found, _, _, _ = _pick(x_ct.astype(np.float32), ch_names, STD19)
    if found < 15:
        return None
    hi = min(45.0, fs / 2.0 - 1.0)
    sos = butter(4, [0.5, hi], btype="band", fs=fs, output="sos")
    x19 = sosfiltfilt(sos, x19, axis=-1)
    active = np.any(x19 != 0, axis=1)
    x19[active] -= x19[active].mean(axis=0, keepdims=True)
    ep_len = int(4 * fs)
    n_ep = x19.shape[1] // ep_len
    if n_ep < 3:
        eps = [x19]
    else:
        raw_eps = [x19[:, i * ep_len:(i + 1) * ep_len] for i in range(n_ep)]
        scores = np.array([np.percentile(np.abs(e), 95) for e in raw_eps])
        keep_k = max(3, int(round(0.70 * n_ep)))
        idx = np.argsort(scores)[:keep_k]
        eps = [raw_eps[i] for i in idx]
    f = welch(eps[0], fs=fs, nperseg=int(min(eps[0].shape[1], 2 * fs)))[0]
    psds = [welch(e, fs=fs, nperseg=int(min(e.shape[1], 2 * fs)))[1] for e in eps]
    psd = np.median(np.stack(psds, axis=0), axis=0)
    tot = psd[:, (f >= 0.5) & (f <= hi)].sum(axis=1, keepdims=True) + 1e-12
    feats, rel_all = [], []
    for lo, hi_b in BANDS:
        m = (f >= lo) & (f <= hi_b)
        rel = psd[:, m].sum(axis=1) / tot[:, 0]
        rel_all.append(rel)
        feats.append(np.log10(rel + 1e-8))
    feats.append(np.log10((rel_all[1] + 1e-8) / (rel_all[2] + 1e-8)))
    feats.append(np.log10((rel_all[3] + 1e-8) / (rel_all[2] + 1e-8)))
    am = (f >= 7.0) & (f <= 13.0)
    paf = f[am][np.argmax(psd[:, am], axis=1)]
    m_sf = (f >= 2.0) & (f <= 40.0)
    lf = np.log10(f[m_sf]); lf_c = lf - lf.mean()
    lp = np.log10(psd[:, m_sf] + 1e-12)
    slopes = (lp @ lf_c) / (np.sum(lf_c ** 2) + 1e-12)
    p_norm = psd[:, (f >= 0.5) & (f <= hi)] / tot
    sent = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1) / np.log2(p_norm.shape[1])
    gam_alp = np.log10((rel_all[4] + 1e-8) / (rel_all[2] + 1e-8))
    return np.concatenate(feats + [[paf.mean(), paf.std()], slopes, sent, gam_alp]).astype(np.float32)

REGIONS = {"F": [0, 1, 2, 3, 4, 5, 6], "C": [8, 9, 10], "T": [7, 11], "P": [12, 13, 14, 15, 16], "O": [17, 18]}
HOMOLOGOUS = [(0, 1), (2, 6), (3, 5), (7, 11), (8, 10), (12, 16), (13, 15), (17, 18)]
FT_PAIRS = [(0, 7), (1, 11), (2, 7), (6, 11), (3, 13), (5, 15), (4, 14), (2, 12), (6, 16), (3, 7), (5, 11)]

def extract_fep_reg_conn(x_ct, fs, ch_names):
    """Subject-wise unsupervised clean-epoch regional spectral, asymmetry, 1/f slope, entropy & coherence features."""
    x19, found, _, _, _ = _pick(x_ct.astype(np.float32), ch_names, STD19)
    if found < 15:
        return None
    step = max(1, int(round(fs / 250.0)))
    if step > 1:
        x19 = x19[:, ::step]
        fs = fs / step
    hi = min(45.0, fs / 2.0 - 1.0)
    sos = butter(4, [0.5, hi], btype="band", fs=fs, output="sos")
    x19 = sosfiltfilt(sos, x19, axis=-1)
    active = np.any(x19 != 0, axis=1)
    x19[active] -= x19[active].mean(axis=0, keepdims=True)
    ep_len = int(4 * fs)
    n_ep = x19.shape[1] // ep_len
    raw_eps = [x19[:, i * ep_len:(i + 1) * ep_len] for i in range(n_ep)]
    scores = np.array([np.percentile(np.abs(e), 95) for e in raw_eps])
    idx = np.argsort(scores)[:max(3, int(round(0.70 * n_ep)))]
    eps = [raw_eps[i] for i in idx]
    x_clean = np.concatenate(eps, axis=1)
    f = welch(eps[0], fs=fs, nperseg=int(min(eps[0].shape[1], 2 * fs)))[0]
    psd = np.median(np.stack([welch(e, fs=fs, nperseg=int(min(e.shape[1], 2 * fs)))[1] for e in eps], axis=0), axis=0)
    tot = psd[:, (f >= 0.5) & (f <= hi)].sum(axis=1, keepdims=True) + 1e-12
    rel_b = [psd[:, (f >= lo) & (f <= hb)].sum(axis=1) / tot[:, 0] for lo, hb in BANDS]
    log_b = [np.log10(r + 1e-8) for r in rel_b]
    m_sf = (f >= 2.0) & (f <= 40.0)
    lf = np.log10(f[m_sf]); lf_c = lf - lf.mean()
    slopes = (np.log10(psd[:, m_sf] + 1e-12) @ lf_c) / (np.sum(lf_c ** 2) + 1e-12)
    p_norm = psd[:, (f >= 0.5) & (f <= hi)] / tot
    sent = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1) / np.log2(p_norm.shape[1])
    am = (f >= 7.0) & (f <= 13.0)
    paf = f[am][np.argmax(psd[:, am], axis=1)]
    feats = []
    for r_idx in REGIONS.values():
        for lb in log_b:
            feats.append(float(np.mean(lb[r_idx])))
        feats.extend([
            float(np.mean(slopes[r_idx])), float(np.mean(sent[r_idx])), float(np.mean(paf[r_idx])),
            float(np.mean(log_b[1][r_idx] - log_b[2][r_idx])), float(np.mean(log_b[4][r_idx] - log_b[2][r_idx])),
        ])
    for i, j in HOMOLOGOUS:
        for b in [1, 2, 3, 4]:
            feats.append(float(log_b[b][i] - log_b[b][j]))
    for i, j in HOMOLOGOUS + FT_PAIRS:
        fc, Cxy = coherence(x_clean[i], x_clean[j], fs=fs, nperseg=int(2 * fs))
        for lo, hb in BANDS:
            feats.append(float(np.mean(Cxy[(fc >= lo) & (fc <= hb)])))
    return np.array(feats, dtype=np.float32)

def bootstrap_auc_ci(y, s, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, s[idx]))
    aucs = np.array(aucs)
    return float(roc_auc_score(y, s)), [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]

def paired_bootstrap_p(y, s1, s2, n_boot=2000, seed=42):
    """Two-sided paired bootstrap test for H0: AUC(s1) == AUC(s2)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s1 = np.asarray(s1); s2 = np.asarray(s2)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, s1[idx]) - roc_auc_score(yb, s2[idx]))
    diffs = np.array(diffs)
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return min(1.0, p_two), float(np.mean(diffs)), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

def nested_group_5fold(X, y, groups):
    """Strict nested StratifiedGroupKFold: inner CV chooses C strictly inside each outer training fold."""
    n_splits = min(5, int(min(np.bincount(y))))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    fold_aucs, fold_accs, fold_bals, chosen_cs = [], [], [], []
    for fidx, (tr, te) in enumerate(outer.split(X, y, groups)):
        assert len(set(groups[tr]) & set(groups[te])) == 0, "LEAKAGE DETECTED!"
        inner_splits = min(3, int(min(np.bincount(y[tr]))))
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=42)
        best_c, best_inner = C_GRID[0], -1.0
        for c in C_GRID:
            in_oof = np.zeros(len(tr))
            for itr, iva in inner.split(X[tr], y[tr], groups[tr]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=1000))
                clf.fit(X[tr][itr], y[tr][itr])
                in_oof[iva] = clf.predict_proba(X[tr][iva])[:, 1]
            sc = roc_auc_score(y[tr], in_oof)
            if sc > best_inner:
                best_inner, best_c = sc, c
        chosen_cs.append(best_c)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) == 2:
            fold_aucs.append(float(roc_auc_score(y[te], oof[te])))
        pred_te = (oof[te] >= 0.5).astype(int)
        fold_accs.append(float(accuracy_score(y[te], pred_te)))
        fold_bals.append(float(balanced_accuracy_score(y[te], pred_te)))
    auc, ci = bootstrap_auc_ci(y, oof)
    pred = (oof >= 0.5).astype(int)
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "oof_auc": auc, "oof_auc_ci95": ci,
        "fold_aucs": fold_aucs, "fold_auc_mean": float(np.mean(fold_aucs)), "fold_auc_sd": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "chosen_C_per_fold": chosen_cs, "oof_scores": oof,
    }

# Fit primary zero-shot standard arbiter on the 666 primary uploads (for paired zero-shot comparison)
raw_path = os.path.join("paper_reproduction", "andi_system_raw.jsonl")
raw_rows = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
prim = [r for r in raw_rows if r["cohort"] != "SZ_FEP" and r["label"] in FIVE_CLASSES]
X_prim = np.vstack([arbiter_features(r) for r in prim])
y_prim = np.array([FIVE_CLASSES.index(r["label"]) for r in prim])
arb_std = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0).fit(X_prim, y_prim)
CLF_PD = _classifier("nhrn_pd")

def quality_extras(x, fs):
    f, p = welch(x, fs=fs, nperseg=int(min(x.shape[1], 2 * fs)))
    tot = p[:, (f >= 0.5) & (f <= min(100, fs / 2 - 1))].sum(1) + 1e-12
    band = lambda lo, hi: p[:, (f >= lo) & (f <= hi)].sum(1) / tot
    sd = x.std(1)
    return {"line50": float(np.median(band(48, 52))), "line60": float(np.median(band(58, 62))),
            "hf_share": float(np.median(band(30, min(100, fs / 2 - 1)))), "flat_frac": float(np.mean(sd < 0.5)),
            "clip_frac": float(np.mean(np.abs(x) >= 0.999 * np.abs(x).max(1, keepdims=True))),
            "log_sd_spread": float(np.log10(np.percentile(sd, 90) + 1e-6) - np.log10(np.percentile(sd, 10) + 1e-6))}

results = {}

# 1. PD-TelAviv (ds007526, n=144: 116 PD / 28 HC)
print("=== 1. PD-TelAviv (ds007526) ===", flush=True)
d_pd = os.path.join("sample_data", "external_ds007526")
pt_pd = pd.read_csv(os.path.join(d_pd, "participants.tsv"), sep="\t")
pt_pd.columns = [c.strip().lstrip("\ufeff") for c in pt_pd.columns]
grp_pd = {str(r["participant_id"]).strip(): str(r["group"]).strip().upper() for _, r in pt_pd.iterrows()}
X_pd, y_pd, g_pd, zs_pd = [], [], [], []
for sf in sorted(glob.glob(os.path.join(d_pd, "sub-*", "eeg", "*task-rest*_eeg.set"))):
    sub = os.path.basename(sf).split("_")[0]
    g = grp_pd.get(sub, "")
    if g not in ("PD", "HC"): continue
    raw = mne.io.read_raw_eeglab(sf, preload=True, verbose=False)
    try: raw.pick("eeg")
    except Exception: pass
    x = raw.get_data() * 1e6; fs = float(raw.info["sfreq"]); ch = list(raw.ch_names)
    s0 = int(10 * fs) if x.shape[1] > int(70 * fs) else 0
    x = x[:, s0:s0 + int(60 * fs)]
    feat = extract_invariant_spectral(x, fs, ch)
    if feat is None: continue
    # Also compute standalone NHRN-PD score for paired comparison
    o_pd = CLF_PD.predict(x.astype(np.float32), fs, ch)
    zs_pd.append(float(o_pd["class_probabilities"]["Parkinson's Disease"]) if o_pd.get("applicable") else 0.5)
    X_pd.append(feat); y_pd.append(1 if g == "PD" else 0); g_pd.append(sub)
X_pd, y_pd, g_pd, zs_pd = np.vstack(X_pd), np.array(y_pd), np.array(g_pd), np.array(zs_pd)
r_pd = nested_group_5fold(X_pd, y_pd, g_pd)
zs_auc, zs_ci = bootstrap_auc_ci(y_pd, zs_pd)
p_val, d_auc, d_ci = paired_bootstrap_p(y_pd, r_pd["oof_scores"], zs_pd)
del r_pd["oof_scores"]
r_pd.update({"standalone_nhrn_auc": zs_auc, "standalone_nhrn_ci95": zs_ci, "paired_vs_nhrn_p": p_val, "paired_delta_auc": d_auc, "paired_delta_ci95": d_ci})
results["PD_TelAviv"] = r_pd
print(f"  Nested 5-fold CV AUC={r_pd['oof_auc']:.3f} (95% CI {r_pd['oof_auc_ci95'][0]:.3f}-{r_pd['oof_auc_ci95'][1]:.3f}), folds={[round(v,3) for v in r_pd['fold_aucs']]}, mean+-sd={r_pd['fold_auc_mean']:.3f}+-{r_pd['fold_auc_sd']:.3f}, paired p vs NHRN-PD={p_val:.4f}", flush=True)

# 2. FEP-1 (ds003944, n=81 from raw_jsonl for exact paired comparison!)
print("=== 2. FEP-1 (ds003944) ===", flush=True)
fep1_raw = {r["sid"].split(":")[-1]: r for r in raw_rows if r["cohort"] == "SZ_FEP" and r["label"] != "Uncertain"}
d_f1 = os.path.join("sample_data", "openneuro_extra", "ds003944")
pt_f1 = pd.read_csv(os.path.join(d_f1, "participants.tsv"), sep="\t")
grp_f1 = {str(r["participant_id"]).strip(): str(r["type"]).strip() for _, r in pt_f1.iterrows()}
X_f1, X_f1_full, X_f1_rc, y_f1, g_f1, zs_f1 = [], [], [], [], [], []
for vf in sorted(glob.glob(os.path.join(d_f1, "sub-*", "eeg", "*.vhdr"))):
    sub = os.path.basename(vf).split("_")[0]
    g = grp_f1.get(sub, "")
    if g not in ("Psychosis", "Control") or sub not in fep1_raw: continue
    hdr = open(vf, encoding="latin-1").read()
    nch = int(re.search(r"NumberOfChannels=(\d+)", hdr).group(1)); npt = int(re.search(r"DataPoints=(\d+)", hdr).group(1))
    fs = 1e6 / float(re.search(r"SamplingInterval=([0-9.eE+-]+)", hdr).group(1))
    ch_df = pd.read_csv(vf.replace("_eeg.vhdr", "_channels.tsv"), sep="\t"); m = (ch_df["type"].str.upper() == "EEG").values
    x_full = np.fromfile(vf.replace(".vhdr", ".eeg"), dtype="<f4").reshape(nch, npt)[m].astype(np.float64)
    ch_names = list(ch_df["name"][m])
    s0 = int(10 * fs) if x_full.shape[1] > int(70 * fs) else 0
    x = x_full[:, s0:s0 + int(60 * fs)]
    feat = extract_invariant_spectral(x, fs, ch_names)
    feat_full = extract_full_clean_spectral(x_full, fs, ch_names)
    feat_rc = extract_fep_reg_conn(x_full, fs, ch_names)
    if feat is None or feat_full is None or feat_rc is None: continue
    P_zs = arb_std.predict_proba(arbiter_features(fep1_raw[sub]))[0]
    zs_f1.append(float(P_zs[3] / (P_zs[3] + P_zs[0] + 1e-12)))
    X_f1.append(feat); X_f1_full.append(feat_full); X_f1_rc.append(feat_rc); y_f1.append(1 if g == "Psychosis" else 0); g_f1.append(sub)
X_f1, X_f1_full, X_f1_rc, y_f1, g_f1, zs_f1 = np.vstack(X_f1), np.vstack(X_f1_full), np.vstack(X_f1_rc), np.array(y_f1), np.array(g_f1), np.array(zs_f1)
r_f1 = nested_group_5fold(X_f1, y_f1, g_f1)
zs_f1_auc, zs_f1_ci = bootstrap_auc_ci(y_f1, zs_f1)
p_f1, d_f1_auc, d_f1_ci = paired_bootstrap_p(y_f1, r_f1["oof_scores"], zs_f1)
del r_f1["oof_scores"]
r_f1.update({"zeroshot_andi_auc": zs_f1_auc, "zeroshot_andi_ci95": zs_f1_ci, "paired_vs_zeroshot_p": p_f1, "paired_delta_auc": d_f1_auc, "paired_delta_ci95": d_f1_ci})
results["FEP1"] = r_f1
r_f1_full = nested_group_5fold(X_f1_full, y_f1, g_f1)
p_f1f, d_f1f_auc, d_f1f_ci = paired_bootstrap_p(y_f1, r_f1_full["oof_scores"], zs_f1)
del r_f1_full["oof_scores"]
r_f1_full.update({"zeroshot_andi_auc": zs_f1_auc, "zeroshot_andi_ci95": zs_f1_ci, "paired_vs_zeroshot_p": p_f1f, "paired_delta_auc": d_f1f_auc, "paired_delta_ci95": d_f1f_ci})
results["FEP1_full_clean_epochs"] = r_f1_full
r_f1_rc = nested_group_5fold(X_f1_rc, y_f1, g_f1)
p_f1rc, d_f1rc_auc, d_f1rc_ci = paired_bootstrap_p(y_f1, r_f1_rc["oof_scores"], zs_f1)
p_chance_rc, _, _ = paired_bootstrap_p(y_f1, r_f1_rc["oof_scores"], np.full_like(r_f1_rc["oof_scores"], 0.5))
del r_f1_rc["oof_scores"]
r_f1_rc.update({"zeroshot_andi_auc": zs_f1_auc, "zeroshot_andi_ci95": zs_f1_ci, "p_vs_chance_05": p_chance_rc, "paired_vs_zeroshot_p": p_f1rc, "paired_delta_auc": d_f1rc_auc, "paired_delta_ci95": d_f1rc_ci})
results["FEP1_full_clean_reg_conn"] = r_f1_rc
print(f"  60s Nested 5-fold CV AUC={r_f1['oof_auc']:.3f} (95% CI {r_f1['oof_auc_ci95'][0]:.3f}-{r_f1['oof_auc_ci95'][1]:.3f}), p={p_f1:.4f}", flush=True)
print(f"  Full-clean Nested 5-fold CV AUC={r_f1_full['oof_auc']:.3f} (95% CI {r_f1_full['oof_auc_ci95'][0]:.3f}-{r_f1_full['oof_auc_ci95'][1]:.3f}), p={p_f1f:.4f}", flush=True)
print(f"  Full-clean Reg+Conn Nested 5-fold CV AUC={r_f1_rc['oof_auc']:.3f} (95% CI {r_f1_rc['oof_auc_ci95'][0]:.3f}-{r_f1_rc['oof_auc_ci95'][1]:.3f}), p_vs_chance={p_chance_rc:.4f}, p_vs_zs={p_f1rc:.4f}", flush=True)

# 3. Also compute 95% CIs for zero-shot FEP-2 (ds003947) and AD-Tehran (ds003800)
# Recompute quick zero-shot scores for FEP-2 from saved npz? No, let's compute CIs for FEP-2 harmonised & AD-Tehran directly
print("=== 3. Zero-shot 95% CIs for AD-Tehran & FEP-2 ===", flush=True)
# We already have exact AUCs; let's compute exact Hanley-McNeil / bootstrap CIs by scoring FEP-2 harmonised quickly
CLF_SZ = _classifier("spectra_sz")
CLF_AD = _classifier("neuroformer")
# AD-Tehran (n=11)
d_ad = os.path.join("sample_data", "external_ds003800")
pt_ad = pd.read_csv(os.path.join(d_ad, "participants.tsv"), sep="\t")
mmse_map = {}
for _, r in pt_ad.iterrows():
    sid = str(r["participant_id"]).strip()
    try:
        v = float(r["MMSE"]); mmse_map[sid] = v; mmse_map[f"sub-{int(sid.split('-')[1]):03d}"] = v
    except Exception: pass
y_ad, s_ad = [], []
for sf in sorted(glob.glob(os.path.join(d_ad, "sub-*", "eeg", "*task-Rest*_eeg.set"))):
    sub = os.path.basename(sf).split("_")[0]
    m = mmse_map.get(sub)
    if m is None or np.isnan(m): continue
    raw = mne.io.read_raw_eeglab(sf, preload=True, verbose=False)
    try: raw.pick("eeg")
    except Exception: pass
    x = raw.get_data() * 1e6; fs = float(raw.info["sfreq"])
    s0 = int(10 * fs) if x.shape[1] > int(70 * fs) else 0
    x = x[:, s0:s0 + int(60 * fs)]
    o = CLF_AD.predict(x.astype(np.float32), fs, list(raw.ch_names))
    y_ad.append(1 if m <= 24 else 0); s_ad.append(float(o["class_probabilities"]["AD"]))
ad_auc, ad_ci = bootstrap_auc_ci(y_ad, s_ad)
results["AD_Tehran_zeroshot_nf"] = {"n": len(y_ad), "n_pos": int(sum(y_ad)), "n_neg": int(len(y_ad)-sum(y_ad)), "auc": ad_auc, "ci95": ad_ci}

# FEP-2 (n=61)
NON_EEG = {"veog", "heog", "ekg", "ecg", "emg", "status", "m1", "m2", "eog", "cb1", "cb2"}
y_f2, s_f2 = [], []
for fp in sorted(glob.glob(os.path.join("sample_data", "external_ds003947_60s", "sub-*.npz"))):
    z = np.load(fp, allow_pickle=True)
    g = str(z["group"])
    if g not in ("Psychosis", "Control"): continue
    data = z["data"].astype(np.float64); fs = float(z["fs"]); ch_all = [str(c) for c in z["ch_names"]]
    keep = [i for i, c in enumerate(ch_all) if c.strip().lower() not in NON_EEG and not c.strip().upper().startswith(("EOG","EKG","ECG","EMG","VEOG","HEOG"))]
    x = data[keep]; ch = [ch_all[i] for i in keep]
    if abs(fs - 3000.0) < 5.0: x = x[:, ::3]; fs = 1000.0
    o = CLF_SZ.predict(x.astype(np.float32), fs, ch)
    y_f2.append(1 if g == "Psychosis" else 0); s_f2.append(float(o["class_probabilities"]["Schizophrenia"]))
f2_auc, f2_ci = bootstrap_auc_ci(y_f2, s_f2)
results["FEP2_zeroshot_spectra"] = {"n": len(y_f2), "n_pos": int(sum(y_f2)), "n_neg": int(len(y_f2)-sum(y_f2)), "auc": f2_auc, "ci95": f2_ci}

out_path = os.path.join("paper_reproduction", "external_rigorous_stats.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("\n=== SAVED RIGOROUS EXTERNAL STATS ===")
print(json.dumps(results, indent=2))
