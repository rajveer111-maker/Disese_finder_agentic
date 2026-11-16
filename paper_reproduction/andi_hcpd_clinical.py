"""
(1) Can HC-vs-PD discrimination be improved without leakage?
    Variant v2 = agent inputs (specialist outputs, telemetry, signal quality) + the 216 EEG spectral features of the upload
    (the monolithic features; Pz excluded). Decision rule fixed before running: v2 replaces the agent only if
      (a) nested participant-grouped 5-fold, choosing v1/v2 by inner CV inside each outer fold, beats v1's nested 5-fold, and
      (b) v2 improves leave-one-participant-out balanced accuracy.
(2) Clinical analysis with the cohorts' own clinical data (never used as model inputs):
    - association of ANDI's participant-level disease score with MMSE (AD cohorts) and with UPDRS / MoCA (Iowa PD);
    - clinical scores of PD patients ANDI missed vs detected;
    - accuracy by sex and age group (fairness / representativeness).
Output: andi_hcpd_clinical.json, andi_agent_v2_lopo_oof.npz
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr, mannwhitneyu
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
SD = os.path.abspath(os.path.join(H, "..", "sample_data"))
O = np.load(os.path.join(H, "andi_system_oof.npz"), allow_pickle=True)
R = pd.DataFrame([json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")]).set_index("uid").loc[O["uid"]].reset_index()
E = np.load(os.path.join(H, "upload_eeg_features.npz"), allow_pickle=True); assert bool(E["verified"])
XE = pd.DataFrame(E["X"], index=E["uid"]).loc[O["uid"]].values
pz = 18; XE = np.delete(XE, list(range(pz * 5, pz * 5 + 5)) + list(range(95 + pz * 5, 95 + pz * 5 + 5)) + [190 + pz, 209 + pz], axis=1)
A = pd.DataFrame({
    "pd_p": R["nhrn_pd_p"].fillna(0.5), "pd_app": R.nhrn_pd_applicable.astype(int), "ad_p": R["nf_AD"].fillna(1 / 3),
    "cn_p": R["nf_CN"].fillna(1 / 3), "ftd_p": R["nf_FTD"].fillna(1 / 3), "nf_app": R.neuroformer_applicable.astype(int),
    "sz_p": R["spectra_sz_p"].fillna(0.5), "sz_app": R.spectra_sz_applicable.astype(int), "gate": R.gate,
    "log_sigma": np.log10(R.sigma + 1e-9), "h_spec": R.h_spec, "log_noise": np.log10(R.noise_hat + 1e-9), "log_nch": np.log2(R.n_ch),
    "line50": R.line50, "line60": R.line60, "hf_share": R.hf_share, "flat_frac": R.flat_frac, "clip_frac": R.clip_frac, "sd_spread": R.log_sd_spread})
prim = O["cohort"] != "SZ_FEP"
X1 = A.values.astype(float)[prim]; X2 = np.hstack([A.values.astype(float), XE])[prim]
y, g, coh, gt, uid = O["y"][prim], O["sid"][prim], O["cohort"][prim], R.gate.values[prim], O["uid"][prim]
clin = y != 4
GB = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0)
OUT = {}


def proba(m, X):
    P = np.zeros((len(X), 5)); P[:, m.classes_] = m.predict_proba(X); return P


def finish(P):
    p = P.argmax(1); p[gt == 0] = 4; return p


def summ(p, P):
    cm = confusion_matrix(y, p, labels=range(5))
    wc = {}
    for c in ["PD_UCSD", "PD_Iowa", "PD_UNM"]:
        m = (coh == c) & clin
        s = P[:, 1] / (P[:, 1] + P[:, 0] + 1e-12)
        df = pd.DataFrame({"g": g[m], "y": (y[m] == 1).astype(int), "s": s[m]}).groupby("g").mean()
        wc[c] = {"sens": float(np.mean(p[m & (y == 1)] == 1)), "spec": float(np.mean(p[m & (y == 0)] == 0)), "auc": float(roc_auc_score(df.y, df.s))}
    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)), "kappa": float(cohen_kappa_score(y, p)),
            "clinical_accuracy": float(accuracy_score(y[clin], p[clin])), "hc_called_pd": int(cm[0, 1]), "pd_called_hc": int(cm[1, 0]),
            "hc_sens": float(cm[0, 0] / cm[0].sum()), "pd_sens": float(cm[1, 1] / cm[1].sum()), "confusion": cm.tolist(), "pd_within": wc}


# ---- (1a) nested 5-fold: v1 alone vs inner choice between v1 and v2
def nested(choose):
    P = np.zeros((len(y), 5)); picks = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X1, y, g):
        cands = {"v1": X1, "v2": X2} if choose else {"v1": X1}
        sc = {}
        for k, X in cands.items():
            pr = np.zeros(len(tr), int)
            for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=1).split(X[tr], y[tr], g[tr]):
                pr[b] = GB().fit(X[tr][a], y[tr][a]).predict(X[tr][b])
            sc[k] = balanced_accuracy_score(y[tr], pr)
        best = max(sc, key=sc.get); picks.append(best)
        P[te] = proba(GB().fit(cands[best][tr], y[tr]), cands[best][te])
    return P, picks


P1n, _ = nested(False); Pcn, picks = nested(True)
OUT["nested5_v1"] = summ(finish(P1n), P1n); OUT["nested5_choose"] = summ(finish(Pcn), Pcn); OUT["nested5_choose"]["picks"] = picks
print("nested 5-fold v1:", {k: round(v, 3) for k, v in OUT["nested5_v1"].items() if isinstance(v, float)}, flush=True)
print("nested 5-fold v1/v2 chosen inside:", picks, {k: round(v, 3) for k, v in OUT["nested5_choose"].items() if isinstance(v, float)}, flush=True)

# ---- (1b) LOPO for v2 (v1 LOPO predictions are the published ones)
V1 = np.load(os.path.join(H, "andi_agent_lopo_oof.npz"), allow_pickle=True); assert (V1["uid"] == uid).all()
P1 = V1["P"]; p1 = V1["pred"]
CACHE = os.path.join(H, "andi_agent_v2_lopo_oof.npz")
if os.path.exists(CACHE):                                   # reuse saved v2 LOPO predictions (same data and settings)
    C = np.load(CACHE, allow_pickle=True); assert (C["uid"] == uid).all(); P2 = C["P"]
else:
    P2 = np.zeros((len(y), 5))
    for i, s in enumerate(np.unique(g)):
        te = g == s; P2[te] = proba(GB().fit(X2[~te], y[~te]), X2[te])
        if i % 100 == 0:
            print(f"  LOPO v2 {i}/{len(np.unique(g))}", flush=True)
p2 = finish(P2)
OUT["lopo_v1"] = summ(p1, P1); OUT["lopo_v2"] = summ(p2, P2)
b, c = int(np.sum((p2 == y) & (p1 != y))), int(np.sum((p2 != y) & (p1 == y)))
OUT["mcnemar_v2_vs_v1"] = {"v2_only": b, "v1_only": c, "p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
adopt = (OUT["nested5_choose"]["balanced_accuracy"] > OUT["nested5_v1"]["balanced_accuracy"]) and (OUT["lopo_v2"]["balanced_accuracy"] > OUT["lopo_v1"]["balanced_accuracy"])
OUT["adopt_v2"] = bool(adopt)
print("LOPO v1:", {k: round(v, 3) for k, v in OUT["lopo_v1"].items() if isinstance(v, float)}, flush=True)
print("LOPO v2:", {k: round(v, 3) for k, v in OUT["lopo_v2"].items() if isinstance(v, float)}, OUT["lopo_v2"]["pd_within"], flush=True)
print("McNemar v2 vs v1:", OUT["mcnemar_v2_vs_v1"], "ADOPT v2:", adopt, flush=True)
np.savez(os.path.join(H, "andi_agent_v2_lopo_oof.npz"), uid=uid, P=P2, pred=p2)

# ---- (2) clinical analysis, for the model that the rule selects
P, p = (P2, p2) if adopt else (P1, p1)
pid = np.array([s.split(":", 1)[1] for s in g])
ad = pd.read_csv(os.path.join(SD, "AD_data", "participants.tsv"), sep="\t").set_index("participant_id")
io_ = pd.read_csv(os.path.join(SD, "openneuro_extra", "ds004584", "participants.tsv"), sep="\t").set_index("participant_id")
un = pd.read_csv(os.path.join(SD, "openneuro_extra", "ds003490", "participants.tsv"), sep="\t").set_index("participant_id")
az = pd.read_csv(os.path.join(SD, "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED_SpreadSheet.csv")).set_index("sn")
CL = {}
# AD: score vs MMSE (participants with AD or CN, both recordings averaged)
m = np.isin(coh, ["AD_EC", "AD_EO"]) & clin
d = pd.DataFrame({"pid": pid[m], "s": (P[m, 2] / (P[m, 2] + P[m, 0] + 1e-12)), "y": y[m]}).groupby("pid").mean()
d["mmse"] = pd.to_numeric(ad.loc[d.index, ad.columns[ad.columns.str.strip() == "MMSE"][0]], errors="coerce").values
d = d.dropna()
r_all = spearmanr(d.s, d.mmse); r_ad = spearmanr(d[d.y == 2].s, d[d.y == 2].mmse)
CL["AD_mmse"] = {"n": int(len(d)), "rho_all": float(r_all.correlation), "p_all": float(r_all.pvalue),
                 "n_ad": int((d.y == 2).sum()), "rho_ad_only": float(r_ad.correlation), "p_ad_only": float(r_ad.pvalue)}
# Iowa PD: score vs UPDRS and MoCA among patients; missed vs detected
m = (coh == "PD_Iowa") & clin
d = pd.DataFrame({"pid": pid[m], "s": P[m, 1] / (P[m, 1] + P[m, 0] + 1e-12), "y": y[m], "hit": (p[m] == 1).astype(float)}).groupby("pid").mean()
d["updrs"] = pd.to_numeric(io_.loc[d.index, "UPDRS"], errors="coerce").values
d["moca"] = pd.to_numeric(io_.loc[d.index, "MOCA"], errors="coerce").values
pdp = d[d.y == 1]
CL["Iowa_PD"] = {}
for k in ["updrs", "moca"]:
    q = pdp.dropna(subset=[k]); r = spearmanr(q.s, q[k])
    det, mis = q[q.hit >= 0.5][k], q[q.hit < 0.5][k]
    mw = mannwhitneyu(det, mis) if len(mis) and len(det) else None
    CL["Iowa_PD"][k] = {"n": int(len(q)), "rho": float(r.correlation), "p": float(r.pvalue),
                        "detected_median": float(det.median()), "missed_median": float(mis.median()) if len(mis) else None,
                        "n_detected": int(len(det)), "n_missed": int(len(mis)), "mw_p": float(mw.pvalue) if mw else None}
hcq = d[d.y == 0].dropna(subset=["moca"])
CL["Iowa_HC_moca_median"] = float(hcq.moca.median()) if len(hcq) else None
# accuracy by sex and age (clinical uploads; cohorts with demographics)
rows = []
for i in np.where(clin)[0]:
    c, q = coh[i], pid[i]
    sex = age = None
    if c in ("AD_EC", "AD_EO") and q in ad.index:
        sex, age = ad.loc[q, "Gender"], ad.loc[q, "Age"]
    elif c == "PD_Iowa" and q in io_.index:
        sex, age = io_.loc[q, "GENDER"], io_.loc[q, "AGE"]
    elif c == "PD_UNM" and q in un.index:
        sex, age = {"Male": "M", "Female": "F"}.get(un.loc[q, "sex"], un.loc[q, "sex"]), un.loc[q, "age"]
    elif c == "SZ_ASZED" and q in az.index:
        sex, age = az.loc[q, "gender"], az.loc[q, "age"]
    if sex is None:
        continue
    rows.append({"pid": g[i], "grp": "PD cohorts" if c.startswith("PD") else "AD/SZ cohorts", "sex": str(sex).strip().upper()[:1], "age": float(age), "ok": int(p[i] == y[i])})
D = pd.DataFrame(rows); D["ageband"] = pd.cut(D.age, [0, 40, 60, 70, 120], labels=["<40", "40-59", "60-69", ">=70"], right=False)
rng = np.random.default_rng(0)


def ci(sub):
    ids = sub.pid.unique(); idx = {s: sub.index[sub.pid == s] for s in ids}; st = []
    for _ in range(2000):
        rr = np.concatenate([idx[s] for s in rng.choice(ids, len(ids))]); st.append(sub.loc[rr, "ok"].mean())
    return [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]


CL["n_uploads_with_demographics"] = int(len(D)); CL["n_participants_with_demographics"] = int(D.pid.nunique())
CL["by_sex"] = {k: {"n": int(len(s)), "participants": int(s.pid.nunique()), "accuracy": float(s.ok.mean()), "ci95": ci(s)} for k, s in D.groupby("sex")}
CL["by_age"] = {str(k): {"n": int(len(s)), "participants": int(s.pid.nunique()), "accuracy": float(s.ok.mean()), "ci95": ci(s)} for k, s in D.groupby("ageband", observed=True)}
# are the subgroup differences explained by the cohort mix? (PD cohorts: hardest comparison, older, more men)
CL["by_cohort_group"] = {k: {"n": int(len(s)), "accuracy": float(s.ok.mean()), "male_share": float((s.sex == "M").mean()), "median_age": float(s.age.median()),
                             "by_sex": {x: {"n": int(len(t)), "accuracy": float(t.ok.mean())} for x, t in s.groupby("sex")}}
                         for k, s in D.groupby("grp")}
OUT["clinical"] = CL; OUT["clinical_model"] = "v2" if adopt else "v1"
print(json.dumps(CL, indent=1), flush=True)
json.dump(OUT, open(os.path.join(H, "andi_hcpd_clinical.json"), "w"), indent=2)
print("saved andi_hcpd_clinical.json")
