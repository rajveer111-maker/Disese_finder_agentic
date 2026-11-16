"""
Final analysis for the manuscript.
Primary population: the six cohorts whose diagnoses match the specialists' targets (ds004504, ds006036, ds002778,
ds004584, ds003490, ASZED) with their corrupted uploads; ds003944 (first-episode psychosis) is an external test cohort
that is never used for training or model selection.
Primary validation: leave-one-participant-out (LOPO) with the arbiter settings selected by the inner CV of the
participant-grouped 5-fold analysis (gradient boosting, depth 3, learning rate 0.05, 300 iterations).
Secondary validation: participant-grouped 5-fold (nested) and its per-fold results; 10 repeated 5-fold splits.
All systems compared on the same uploads; participant-cluster bootstrap 95% CIs (2,000 resamples); exact McNemar.
Output: andi_final.json, fig_andi_5class.png
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, roc_auc_score, f1_score, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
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
SPEC = ["pd_p", "pd_app", "ad_p", "cn_p", "ftd_p", "nf_app", "sz_p", "sz_app"]
TEL = ["gate", "log_sigma", "h_spec", "log_noise", "log_nch"]
QUAL = TEL + ["line50", "line60", "hf_share", "flat_frac", "clip_frac", "sd_spread"]
CL = ["HC", "PD", "AD", "SZ", "Uncertain"]
DIS = {"AD_EC": 2, "AD_EO": 2, "PD_UCSD": 1, "PD_Iowa": 1, "PD_UNM": 1, "SZ_ASZED": 3}
y_all, g_all, coh_all, gate_all, pa_all = O["y"], O["sid"], O["cohort"], R.gate.values, O["pred_rules"]
prim = coh_all != "SZ_FEP"; ext = ~prim
y, g, coh, gt, pa = y_all[prim], g_all[prim], coh_all[prim], gate_all[prim], pa_all[prim]
clin = y != 4
GB = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0)
OUT = {"n_uploads": int(prim.sum()), "n_participants": int(len(np.unique(g))), "n_clinical": int(clin.sum()), "n_uncertain": int((y == 4).sum()),
       "uploads_by_class": {c: int((y == k).sum()) for k, c in enumerate(CL)}}


def proba(m, X):
    P = np.zeros((len(X), 5)); P[:, m.classes_] = m.predict_proba(X); return P


def lopo(X):
    P = np.zeros((len(y), 5))
    for s in np.unique(g):
        te = g == s; P[te] = proba(GB().fit(X[~te], y[~te]), X[te])
    p = P.argmax(1); p[gt == 0] = 4; return P, p


def ci(p, n=2000, seed=0):
    rng = np.random.default_rng(seed); ids = np.unique(g); idx = {s: np.where(g == s)[0] for s in ids}; st = []
    for _ in range(n):
        rows = np.concatenate([idx[s] for s in rng.choice(ids, len(ids), replace=True)]); yy, pp = y[rows], p[rows]; cc = yy != 4
        st.append([accuracy_score(yy, pp), balanced_accuracy_score(yy, pp), cohen_kappa_score(yy, pp), accuracy_score(yy[cc], pp[cc])])
    lo, hi = np.percentile(st, [2.5, 97.5], axis=0)
    return {k: [float(a), float(b)] for k, a, b in zip(["accuracy", "balanced_accuracy", "kappa", "clinical_accuracy"], lo, hi)}


def summary(p, P=None, boot=False):
    cm = confusion_matrix(y, p, labels=range(5)); cw = {}
    for c in range(5):
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        cw[CL[c]] = {"n": int(cm[c].sum()), "sensitivity": float(tp / max(1, tp + fn)), "specificity": float(tn / max(1, tn + fp)),
                     "precision": float(tp / max(1, tp + fp)), "f1": float(2 * tp / max(1, 2 * tp + fp + fn))}
    r = {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)), "kappa": float(cohen_kappa_score(y, p)),
         "macro_f1": float(f1_score(y, p, average="macro")), "clinical_accuracy": float(accuracy_score(y[clin], p[clin])),
         "uncertain_recall": float(np.mean(p[y == 4] == 4)), "confusion": cm.tolist(), "classwise": cw,
         "by_cohort": {k: float(accuracy_score(y[coh == k], p[coh == k])) for k in DIS}}
    if P is not None:
        wc = {}
        for k, d in DIS.items():
            m = (coh == k) & clin; s = P[:, d] / (P[:, d] + P[:, 0] + 1e-12)
            df = pd.DataFrame({"g": g[m], "y": (y[m] == d).astype(int), "s": s[m]}).groupby("g").mean()
            wc[k] = {"n_patients": int(df.y.sum()), "n_controls": int((1 - df.y).sum()), "sensitivity": float(np.mean(p[m & (y == d)] == d)),
                     "specificity": float(np.mean(p[m & (y == 0)] == 0)), "auc": float(roc_auc_score(df.y, df.s))}
        r["within_cohort"] = wc
    if boot:
        r["ci95"] = ci(p)
    return r


def mcnemar(p1, p2):
    a, b = p1 == y, p2 == y; x, z = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return {"first_only_correct": x, "second_only_correct": z, "p_exact": float(binomtest(x, x + z, 0.5).pvalue) if x + z else 1.0}


def line(tag, r):
    c = r.get("ci95", {})
    s = f" [{c['accuracy'][0]*100:.1f}-{c['accuracy'][1]*100:.1f}]" if c else ""
    print(f"{tag:44s} acc {r['accuracy']*100:5.1f}{s} bal {r['balanced_accuracy']*100:5.1f} kappa {r['kappa']:.3f} clin {r['clinical_accuracy']*100:5.1f} unc {r['uncertain_recall']*100:5.1f}", flush=True)


X_agent = A.values.astype(float)[prim]
# deployed rules
OUT["rules"] = summary(pa, boot=True); line("deployed rules", OUT["rules"])
# improved agent, LOPO (primary)
P_ag, p_ag = lopo(X_agent)
OUT["agent_lopo"] = summary(p_ag, P_ag, boot=True); line("improved agent, LOPO", OUT["agent_lopo"])
OUT["mcnemar_agent_vs_rules"] = mcnemar(p_ag, pa)
conf, corr = P_ag.max(1), (P_ag.argmax(1) == y).astype(float); ece = 0.0
for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.any(): ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
OUT["agent_lopo"]["ece_top_label"] = float(ece)
sel = []
for cov in [1.0, 0.9, 0.8, 0.7]:
    thr = np.quantile(conf[clin & (p_ag != 4)], 1 - cov) if cov < 1 else -1
    ps = p_ag.copy(); ps[(conf < thr) & (ps != 4)] = 4; ans = clin & (ps != 4)
    sel.append({"coverage": float(ans.sum() / clin.sum()), "accuracy": float(np.mean(ps[ans] == y[ans])), "balanced_accuracy": float(balanced_accuracy_score(y[ans], ps[ans]))})
OUT["agent_lopo"]["selective"] = sel
OUT["agent_lopo"]["uncertain_recall_by_artifact"] = {k: float(np.mean(p_ag[(R.corruption.values[prim] == k)] == 4)) for k in sorted(R.corruption.dropna().unique())}
OUT["gate_by_artifact"] = {k: float(np.mean(gt[(R.corruption.values[prim] == k)] == 0)) for k in sorted(R.corruption.dropna().unique())}
print("   within:", {k: (round(v['sensitivity'] * 100), round(v['specificity'] * 100), round(v['auc'], 2)) for k, v in OUT["agent_lopo"]["within_cohort"].items()}, flush=True)
print("   selective:", [(round(s['coverage'] * 100, 1), round(s['accuracy'] * 100, 1)) for s in sel], "ECE", round(ece, 3), "McNemar vs rules", OUT["mcnemar_agent_vs_rules"], flush=True)

# agent, participant-grouped 5-fold (nested selection) and per-fold, plus 10 repeated splits (fixed settings)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
FAM = {"gboost": GB, "logreg": lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))}
P5 = np.zeros((len(y), 5)); folds = []; chosen = []
for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X_agent, y, g)):
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=1); sc = {}
    for n, mk in FAM.items():
        pr = np.zeros(len(tr), int)
        for a, b in inner.split(X_agent[tr], y[tr], g[tr]):
            pr[b] = mk().fit(X_agent[tr][a], y[tr][a]).predict(X_agent[tr][b])
        sc[n] = balanced_accuracy_score(y[tr], pr)
    best = max(sc, key=sc.get); chosen.append(best)
    P5[te] = proba(FAM[best]().fit(X_agent[tr], y[tr]), X_agent[te]); folds.append(te)
p5 = P5.argmax(1); p5[gt == 0] = 4
OUT["agent_5fold"] = summary(p5, boot=True); OUT["agent_5fold"]["chosen"] = chosen
OUT["agent_5fold"]["folds"] = [{"fold": i + 1, "n": int(len(te)), "accuracy": float(accuracy_score(y[te], p5[te])),
                                "kappa": float(cohen_kappa_score(y[te], p5[te])), "rules_accuracy": float(accuracy_score(y[te], pa[te]))} for i, te in enumerate(folds)]
line("improved agent, 5-fold (nested)", OUT["agent_5fold"]); print("   folds:", [round(f["accuracy"] * 100, 1) for f in OUT["agent_5fold"]["folds"]], chosen, flush=True)
rep = []
for s in range(10):
    Pr = np.zeros((len(y), 5))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=100 + s).split(X_agent, y, g):
        Pr[te] = proba(GB().fit(X_agent[tr], y[tr]), X_agent[te])
    pr = Pr.argmax(1); pr[gt == 0] = 4; rep.append([accuracy_score(y, pr), balanced_accuracy_score(y, pr), cohen_kappa_score(y, pr)])
rep = np.array(rep)
OUT["agent_repeated_5fold"] = {"accuracy_mean": float(rep[:, 0].mean()), "accuracy_sd": float(rep[:, 0].std(ddof=1)),
                               "balanced_mean": float(rep[:, 1].mean()), "balanced_sd": float(rep[:, 1].std(ddof=1)),
                               "kappa_mean": float(rep[:, 2].mean()), "kappa_sd": float(rep[:, 2].std(ddof=1))}
print(f"   repeated 5-fold x10: acc {rep[:,0].mean()*100:.1f} ± {rep[:,0].std(ddof=1)*100:.1f}, bal {rep[:,1].mean()*100:.1f} ± {rep[:,1].std(ddof=1)*100:.1f}", flush=True)

# agent ablation and site-proxy control (LOPO)
cols = list(A.columns)
for name, cs in [("specialist outputs only", SPEC), ("+ telemetry", SPEC + TEL),
                 ("full agent without channel count and 50/60 Hz features", [c for c in cols if c not in ("log_nch", "line50", "line60")])]:
    Pz, pz_ = lopo(A[cs].values.astype(float)[prim]); OUT.setdefault("ablation", {})[name] = summary(pz_, Pz); line(f"ablation: {name}", OUT["ablation"][name])
# monolithic baselines (LOPO)
for name, X in [("monolithic: EEG features", XE[prim]), ("monolithic: EEG + telemetry/quality", np.hstack([XE, A[QUAL].values])[prim])]:
    Pm, pm = lopo(X.astype(float)); r = summary(pm, Pm, boot=True); r["mcnemar_agent_vs_this"] = mcnemar(p_ag, pm)
    OUT.setdefault("monolithic", {})[name] = r; line(name, r); print("   McNemar agent vs this:", r["mcnemar_agent_vs_this"], flush=True)

# external cohort ds003944 (never used for training)
m_ag = GB().fit(X_agent, y)
Xe = A.values.astype(float)[ext]; ye = y_all[ext]; ge = g_all[ext]; Pe = proba(m_ag, Xe); pe = Pe.argmax(1); pe[gate_all[ext] == 0] = 4
ce = ye != 4; s = Pe[:, 3] / (Pe[:, 3] + Pe[:, 0] + 1e-12)
df = pd.DataFrame({"g": ge[ce], "y": (ye[ce] == 3).astype(int), "s": s[ce]}).groupby("g").mean()
OUT["external"] = {"n_uploads": int(len(ye)), "n_clinical": int(ce.sum()), "n_corrupted": int((ye == 4).sum()),
                   "agent": {"uncertain_recall": float(np.mean(pe[ye == 4] == 4)), "clinical_called_uncertain": float(np.mean(pe[ce] == 4)),
                             "clinical_accuracy": float(np.mean(pe[ce] == ye[ce])), "sz_vs_hc_auc": float(roc_auc_score(df.y, df.s)),
                             "clinical_called": {c: int(np.sum(pe[ce] == k)) for k, c in enumerate(CL)}},
                   "rules": {"uncertain_recall": float(np.mean(pa_all[ext][ye == 4] == 4)), "clinical_accuracy": float(np.mean(pa_all[ext][ce] == ye[ce])),
                             "clinical_called": {c: int(np.sum(pa_all[ext][ce] == k)) for k, c in enumerate(CL)}}}
print("external ds003944:", json.dumps(OUT["external"]), flush=True)
json.dump(OUT, open(os.path.join(H, "andi_final.json"), "w"), indent=2)

# figure: five-class confusion matrices, deployed rules vs improved agent (LOPO), primary population
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
BL = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "savefig.dpi": 300})
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.2)); lab = ["HC", "PD", "AD", "SZ", "Unc."]
PANELS = {"mono": OUT["monolithic"]["monolithic: EEG + telemetry/quality"], "agent": OUT["agent_lopo"]}
for ax, key, title in [(axs[0], "mono", "(a) Monolithic classifier (EEG + quality)"), (axs[1], "agent", "(b) ANDI agent")]:
    cm = np.array(PANELS[key]["confusion"], float); rn = cm / cm.sum(1, keepdims=True); ax.imshow(rn, cmap=BL, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{int(cm[i, j])}\n{rn[i, j]*100:.0f}%", ha="center", va="center", fontsize=6.5, color="#fff" if rn[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    o = PANELS[key]; ax.set_title(f"{title}\nacc {o['accuracy']*100:.1f}%, bal. acc {o['balanced_accuracy']*100:.1f}%, $\\kappa$ {o['kappa']:.2f}", fontsize=7.5, fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(H, "..", "fig_andi_5class.png"))
print("saved andi_final.json, fig_andi_5class.png")
