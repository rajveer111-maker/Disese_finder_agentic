"""
Five-class evaluation (HC, PD, AD, SZ, Uncertain) of the ANDI agent running the released specialist weights,
from andi_system_raw.jsonl. Compares
  A. ANDI rules as deployed: gate reject -> Uncertain; otherwise the specialist with the highest disease
     probability >= 0.5 wins unless delta_conflict > 0.40 (-> Uncertain); otherwise HC.
  B. Improved agent: the same hard gate, then a learned arbiter over the specialist outputs, applicability
     flags, telemetry and extra signal-quality measures. Model family (logistic regression vs. gradient
     boosting) is chosen by inner participant-grouped CV; outer participant-grouped 5-fold CV for evaluation.
     A person's clean and corrupted uploads always share a fold.
  C. Selective prediction: the improved agent answers "Uncertain" when its confidence is below a threshold;
     accuracy on answered clinical uploads is reported with coverage.
  D. Leave-one-cohort-out arbiter (generalization of the agent layer to an unseen cohort).
Specialists saw some cohorts in training (NHRN-PD: UCSD, Iowa, UNM; Neuroformer: ds004504 participants, incl.
ds006036; SPECTRA-SZ: ASZED); results are also reported for the cohort no specialist saw (ds003944).
Output: andi_system_results.json, fig_andi_5class.png
"""
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, cohen_kappa_score, f1_score

H = os.path.dirname(os.path.abspath(__file__))
R = pd.DataFrame([json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")])
C = ["HC", "PD", "AD", "SZ", "Uncertain"]
R = R[R.label.isin(C)].reset_index(drop=True)
# participant groups: one person = one group; ds004504 (EC) and ds006036 (EO) are the same people
R["sid"] = [s if c.startswith("AD_") else f"{c}:{s.split(':', 1)[1]}" for c, s in zip(R.cohort, R.sid)]
y = R.label.map(C.index).values; g = R.sid.values
SEEN = {"AD_EC": "Neuroformer", "AD_EO": "Neuroformer (same people)", "PD_UCSD": "NHRN-PD", "PD_Iowa": "NHRN-PD",
        "PD_UNM": "NHRN-PD", "SZ_ASZED": "SPECTRA-SZ", "SZ_FEP": "none"}
OUT = {"n_uploads": int(len(R)), "n_participants": int(R.sid.nunique()),
       "uploads_by_class": R.label.value_counts().to_dict(), "uploads_by_cohort": R.cohort.value_counts().to_dict(),
       "specialist_trained_on": SEEN}


def metrics(t, p, name):
    cm = confusion_matrix(t, p, labels=range(5)); cw = {}
    for c in range(5):
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        cw[C[c]] = {"n": int(cm[c].sum()), "sensitivity": float(tp / max(1, tp + fn)), "specificity": float(tn / max(1, tn + fp)),
                    "precision": float(tp / max(1, tp + fp)), "f1": float(2 * tp / max(1, 2 * tp + fp + fn))}
    r = {"accuracy": float(accuracy_score(t, p)), "balanced_accuracy": float(balanced_accuracy_score(t, p)),
         "macro_f1": float(f1_score(t, p, average="macro")), "kappa": float(cohen_kappa_score(t, p)),
         "confusion_rows_true_cols_pred": cm.tolist(), "classwise": cw,
         "by_cohort_accuracy": {k: float(accuracy_score(t[R.cohort.values == k], p[R.cohort.values == k])) for k in sorted(R.cohort.unique())}}
    print(f"{name:34s} acc {r['accuracy']*100:5.1f}% bal {r['balanced_accuracy']*100:5.1f}% macroF1 {r['macro_f1']*100:5.1f} kappa {r['kappa']:.3f}")
    print("   per class sens:", {k: round(v['sensitivity'] * 100, 1) for k, v in cw.items()})
    print("   by cohort acc:", {k: round(v * 100, 1) for k, v in r["by_cohort_accuracy"].items()})
    return r


# ── A. deployed rules ──
def rule(row):
    if row.gate == 0:
        return 4
    P = {}
    if row.nhrn_pd_applicable: P[1] = row.nhrn_pd_p
    if row.neuroformer_applicable: P[2] = row.nf_AD
    if row.spectra_sz_applicable: P[3] = row.spectra_sz_p
    if not P:
        return 4
    dom = max(P, key=P.get); delta = 1 - P[dom] / (sum(P.values()) + 1e-8)
    if P[dom] >= 0.5:
        return 4 if delta > 0.40 else dom
    return 0


pa = np.array([rule(r) for r in R.itertuples()])
OUT["A_rules_as_deployed"] = metrics(y, pa, "A. ANDI rules (deployed)")

# ── B. learned arbiter ──
F = pd.DataFrame({
    "pd_p": R.get("nhrn_pd_p", pd.Series(np.nan, index=R.index)).fillna(0.5), "pd_app": R.nhrn_pd_applicable.astype(int),
    "ad_p": R.get("nf_AD").fillna(1 / 3), "cn_p": R.get("nf_CN").fillna(1 / 3), "ftd_p": R.get("nf_FTD").fillna(1 / 3),
    "nf_app": R.neuroformer_applicable.astype(int), "sz_p": R.get("spectra_sz_p").fillna(0.5), "sz_app": R.spectra_sz_applicable.astype(int),
    "gate": R.gate, "log_sigma": np.log10(R.sigma + 1e-9), "h_spec": R.h_spec, "log_noise": np.log10(R.noise_hat + 1e-9),
    "log_nch": np.log2(R.n_ch), "line50": R.line50, "line60": R.line60, "hf_share": R.hf_share, "flat_frac": R.flat_frac,
    "clip_frac": R.clip_frac, "sd_spread": R.log_sd_spread})
X = F.values.astype(float)
FAM = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
       "gboost": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0)}


def fit_predict(Xtr, ytr, gtr, Xte):
    """Inner participant-grouped CV picks the model family on training data only."""
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=1); score = {}
    for name, mk in FAM.items():
        pr = np.zeros(len(ytr), int)
        for a, b in inner.split(Xtr, ytr, gtr):
            pr[b] = mk().fit(Xtr[a], ytr[a]).predict(Xtr[b])
        score[name] = balanced_accuracy_score(ytr, pr)
    best = max(score, key=score.get); m = FAM[best]().fit(Xtr, ytr)
    P = np.zeros((len(Xte), 5)); P[:, m.classes_] = m.predict_proba(Xte); return P, best


P = np.zeros((len(y), 5)); chosen = []; fold_of = np.zeros(len(y), int)
for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g)):
    assert not set(g[tr]) & set(g[te])
    P[te], b = fit_predict(X[tr], y[tr], g[tr], X[te]); chosen.append(b); fold_of[te] = k
pb = P.argmax(1); pb[R.gate.values == 0] = 4                       # hard gate kept
OUT["B_learned_arbiter"] = metrics(y, pb, "B. Improved agent (learned arbiter)")
OUT["B_learned_arbiter"]["model_family_per_fold"] = chosen
np.savez(os.path.join(H, "andi_system_oof.npz"), uid=R.uid.values.astype(str), cohort=R.cohort.values.astype(str),
         sid=g.astype(str), y=y, P=P, pred_rules=pa, pred_agent=pb, fold=fold_of)
OUT["uncertain_recall_by_artifact"] = {k: {"n": int(m.sum()), "gate": float(np.mean(R.gate.values[m] == 0)),
                                           "rules": float(np.mean(pa[m] == 4)), "improved": float(np.mean(pb[m] == 4))}
                                       for k in sorted(R.corruption.dropna().unique()) for m in [(R.corruption == k).values]}
print("Uncertain recall by artifact (gate / rules / improved):",
      {k: (v["n"], round(v["gate"] * 100), round(v["rules"] * 100), round(v["improved"] * 100)) for k, v in OUT["uncertain_recall_by_artifact"].items()})

# per-fold results, calibration, clinical-only accuracy, paired McNemar (improved vs deployed rules)
from scipy.stats import binomtest
OUT["B_folds"] = []
for k in range(5):
    m = fold_of == k
    OUT["B_folds"].append({"fold": k + 1, "n": int(m.sum()), "accuracy": float(accuracy_score(y[m], pb[m])),
                           "balanced_accuracy": float(balanced_accuracy_score(y[m], pb[m])), "kappa": float(cohen_kappa_score(y[m], pb[m])),
                           "rules_accuracy": float(accuracy_score(y[m], pa[m]))})
conf, corr = P.max(1), (P.argmax(1) == y).astype(float); ece, rel = 0.0, []
for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.any():
        ece += m.mean() * abs(corr[m].mean() - conf[m].mean()); rel.append({"bin": [lo, hi], "n": int(m.sum()), "conf": float(conf[m].mean()), "acc": float(corr[m].mean())})
OUT["B_calibration"] = {"ece_top_label": float(ece), "reliability": rel}
clin = y != 4
for key, pp in [("A_rules_as_deployed", pa), ("B_learned_arbiter", pb)]:
    OUT[key]["clinical_only"] = {"n": int(clin.sum()), "accuracy": float(accuracy_score(y[clin], pp[clin])),
                                 "balanced_accuracy": float(balanced_accuracy_score(y[clin], pp[clin]))}
okA, okB = pa == y, pb == y; b_, c_ = int(np.sum(okB & ~okA)), int(np.sum(~okB & okA))
OUT["mcnemar_improved_vs_rules"] = {"improved_only_correct": b_, "rules_only_correct": c_,
                                     "p_exact": float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0}
print(f"folds: {[round(f['accuracy']*100,1) for f in OUT['B_folds']]} | ECE {ece:.3f} | clinical-only acc rules "
      f"{OUT['A_rules_as_deployed']['clinical_only']['accuracy']*100:.1f}% improved {OUT['B_learned_arbiter']['clinical_only']['accuracy']*100:.1f}% "
      f"| McNemar b={b_} c={c_} p={OUT['mcnemar_improved_vs_rules']['p_exact']:.2g}")

# ablation of the agent layer (same outer folds)
cols = list(F.columns)
SETS = {"specialist outputs only": ["pd_p", "pd_app", "ad_p", "cn_p", "ftd_p", "nf_app", "sz_p", "sz_app"],
        "+ telemetry (gate, sigma, H_spec, noise, channels)": ["pd_p", "pd_app", "ad_p", "cn_p", "ftd_p", "nf_app", "sz_p", "sz_app",
                                                              "gate", "log_sigma", "h_spec", "log_noise", "log_nch"],
        "+ extra signal-quality measures (full agent)": cols}
OUT["ablation"] = {}
for name, cs in SETS.items():
    idx = [cols.index(c) for c in cs]; Pa = np.zeros((len(y), 5))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g):
        Pa[te], _ = fit_predict(X[tr][:, idx], y[tr], g[tr], X[te][:, idx])
    for gate_on in (True, False):
        pz = Pa.argmax(1)
        if gate_on:
            pz[R.gate.values == 0] = 4
        key = f"{name} | {'with' if gate_on else 'without'} hard gate"
        OUT["ablation"][key] = {"accuracy": float(accuracy_score(y, pz)), "balanced_accuracy": float(balanced_accuracy_score(y, pz)),
                                "uncertain_recall": float(np.mean(pz[y == 4] == 4)), "clinical_accuracy": float(accuracy_score(y[clin], pz[clin]))}
        print(f"ablation {key:72s} acc {accuracy_score(y, pz)*100:5.1f} bal {balanced_accuracy_score(y, pz)*100:5.1f} unc-recall {np.mean(pz[y == 4] == 4)*100:5.1f}")

# ── C. selective prediction ──
conf = P.max(1); clin = y != 4; OUT["C_selective"] = []
for cov in [1.0, 0.9, 0.8, 0.7]:
    thr = np.quantile(conf[clin & (pb != 4)], 1 - cov) if cov < 1 else -1
    ps = pb.copy(); ps[(conf < thr) & (ps != 4)] = 4
    ans = clin & (ps != 4)
    r = {"target_coverage": cov, "coverage_clinical": float(ans.sum() / clin.sum()),
         "accuracy_on_answered": float(np.mean(ps[ans] == y[ans])),
         "balanced_accuracy_on_answered": float(balanced_accuracy_score(y[ans], ps[ans])),
         "uncertain_recall": float(np.mean(ps[y == 4] == 4))}
    OUT["C_selective"].append(r)
    print(f"C. coverage {r['coverage_clinical']*100:5.1f}% -> accuracy on answered {r['accuracy_on_answered']*100:5.1f}% (bal {r['balanced_accuracy_on_answered']*100:5.1f}%), Uncertain recall {r['uncertain_recall']*100:.1f}%")

# ── D. leave-one-cohort-out arbiter ──
OUT["D_leave_one_cohort_out"] = {}
for k in sorted(R.cohort.unique()):
    te = R.cohort.values == k; tr = ~te
    Pk, _ = fit_predict(X[tr], y[tr], g[tr], X[te]); pk = Pk.argmax(1); pk[R.gate.values[te] == 0] = 4
    OUT["D_leave_one_cohort_out"][k] = {"accuracy": float(accuracy_score(y[te], pk)), "rules_accuracy": float(accuracy_score(y[te], pa[te])),
                                        "n": int(te.sum())}
    print(f"D. held-out cohort {k:9s} n={te.sum():3d} arbiter acc {accuracy_score(y[te], pk)*100:5.1f}% | rules acc {accuracy_score(y[te], pa[te])*100:5.1f}%")
json.dump(OUT, open(os.path.join(H, "andi_system_results.json"), "w"), indent=2, default=float)

# ── figure: rules vs improved agent ──
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
BL = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "savefig.dpi": 300})
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.2))
lab = ["HC", "PD", "AD", "SZ", "Unc."]
for ax, key, title in [(axs[0], "A_rules_as_deployed", "(a) ANDI rules as deployed"), (axs[1], "B_learned_arbiter", "(b) Improved agent (learned arbiter)")]:
    cm = np.array(OUT[key]["confusion_rows_true_cols_pred"], float); rn = cm / cm.sum(1, keepdims=True)
    ax.imshow(rn, cmap=BL, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{int(cm[i, j])}\n{rn[i, j]*100:.0f}%", ha="center", va="center", fontsize=6.5, color="#fff" if rn[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    o = OUT[key]; ax.set_title(f"{title}\nacc {o['accuracy']*100:.1f}%, bal. acc {o['balanced_accuracy']*100:.1f}%, $\\kappa$ {o['kappa']:.2f}", fontsize=7.5, fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(H, "..", "fig_andi_5class.png"))
print("saved andi_system_results.json, fig_andi_5class.png")
