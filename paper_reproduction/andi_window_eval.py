"""
Does NHRN-PD's window-level output help the arbiter separate PD from HC?
v1 = published agent inputs; v3 = v1 + the s.d., 10th and 90th percentiles, and share of 2-s windows with P(PD) >= 0.5
(nhrn_window_features.npz; neutral values 0 / 0.5 / 0.5 / 0.5 where NHRN-PD is not applicable, like P(PD) itself).
Decision rule fixed before running (as for v2): v3 replaces the agent only if
  (a) nested participant-grouped 5-fold, choosing v1/v3 by inner CV inside each outer fold, beats v1's nested 5-fold, and
  (b) v3 improves leave-one-participant-out balanced accuracy.
Output: andi_window_eval.json, andi_agent_v3_lopo_oof.npz
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
O = np.load(os.path.join(H, "andi_system_oof.npz"), allow_pickle=True)
R = pd.DataFrame([json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")]).set_index("uid").loc[O["uid"]].reset_index()
NW = np.load(os.path.join(H, "nhrn_window_features.npz"), allow_pickle=True); assert bool(NW["verified"])
Wd = pd.DataFrame(NW["W"], index=NW["uid"], columns=["w_sd", "w_q10", "w_q90", "w_frac"])
A = pd.DataFrame({
    "pd_p": R["nhrn_pd_p"].fillna(0.5), "pd_app": R.nhrn_pd_applicable.astype(int), "ad_p": R["nf_AD"].fillna(1 / 3),
    "cn_p": R["nf_CN"].fillna(1 / 3), "ftd_p": R["nf_FTD"].fillna(1 / 3), "nf_app": R.neuroformer_applicable.astype(int),
    "sz_p": R["spectra_sz_p"].fillna(0.5), "sz_app": R.spectra_sz_applicable.astype(int), "gate": R.gate,
    "log_sigma": np.log10(R.sigma + 1e-9), "h_spec": R.h_spec, "log_noise": np.log10(R.noise_hat + 1e-9), "log_nch": np.log2(R.n_ch),
    "line50": R.line50, "line60": R.line60, "hf_share": R.hf_share, "flat_frac": R.flat_frac, "clip_frac": R.clip_frac, "sd_spread": R.log_sd_spread})
app = R.nhrn_pd_applicable.astype(bool).values
missing = [u for u, a in zip(R.uid, app) if a and u not in Wd.index]
assert not missing, f"{len(missing)} applicable uploads without window features"
Wf = pd.DataFrame({"w_sd": 0.0, "w_q10": 0.5, "w_q90": 0.5, "w_frac": 0.5}, index=R.uid)
Wf.loc[[u for u, a in zip(R.uid, app) if a]] = Wd.loc[[u for u, a in zip(R.uid, app) if a]].values
prim = O["cohort"] != "SZ_FEP"
X1 = A.values.astype(float)[prim]; X3 = np.hstack([A.values.astype(float), Wf.values.astype(float)])[prim]
y, g, coh, gt, uid = O["y"][prim], O["sid"][prim], O["cohort"][prim], R.gate.values[prim], O["uid"][prim]
GB = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0)


def proba(m, X):
    P = np.zeros((len(X), 5)); P[:, m.classes_] = m.predict_proba(X); return P


def finish(P):
    p = P.argmax(1); p[gt == 0] = 4; return p


def summ(p, P):
    cm = confusion_matrix(y, p, labels=range(5)); wc = {}
    for c in ["PD_UCSD", "PD_Iowa", "PD_UNM"]:
        m = (coh == c) & (y != 4); s = P[:, 1] / (P[:, 1] + P[:, 0] + 1e-12)
        df = pd.DataFrame({"g": g[m], "y": (y[m] == 1).astype(int), "s": s[m]}).groupby("g").mean()
        wc[c] = {"sens": float(np.mean(p[m & (y == 1)] == 1)), "spec": float(np.mean(p[m & (y == 0)] == 0)), "auc": float(roc_auc_score(df.y, df.s))}
    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)), "kappa": float(cohen_kappa_score(y, p)),
            "hc_sens": float(cm[0, 0] / cm[0].sum()), "pd_sens": float(cm[1, 1] / cm[1].sum()), "hc_called_pd": int(cm[0, 1]), "pd_called_hc": int(cm[1, 0]),
            "confusion": cm.tolist(), "pd_within": wc}


def nested(choose):
    P = np.zeros((len(y), 5)); picks = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X1, y, g):
        cands = {"v1": X1, "v3": X3} if choose else {"v1": X1}; sc = {}
        for k, X in cands.items():
            pr = np.zeros(len(tr), int)
            for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=1).split(X[tr], y[tr], g[tr]):
                pr[b] = GB().fit(X[tr][a], y[tr][a]).predict(X[tr][b])
            sc[k] = balanced_accuracy_score(y[tr], pr)
        best = max(sc, key=sc.get); picks.append(best); P[te] = proba(GB().fit(cands[best][tr], y[tr]), cands[best][te])
    return P, picks


OUT = {}
P1n, _ = nested(False); Pcn, picks = nested(True)
OUT["nested5_v1"] = summ(finish(P1n), P1n); OUT["nested5_choose"] = summ(finish(Pcn), Pcn); OUT["nested5_choose"]["picks"] = picks
V1 = np.load(os.path.join(H, "andi_agent_lopo_oof.npz"), allow_pickle=True); assert (V1["uid"] == uid).all()
P3 = np.zeros((len(y), 5))
for s in np.unique(g):
    te = g == s; P3[te] = proba(GB().fit(X3[~te], y[~te]), X3[te])
p3 = finish(P3); p1 = V1["pred"]
OUT["lopo_v1"] = summ(p1, V1["P"]); OUT["lopo_v3"] = summ(p3, P3)
b, c = int(np.sum((p3 == y) & (p1 != y))), int(np.sum((p3 != y) & (p1 == y)))
OUT["mcnemar_v3_vs_v1"] = {"v3_only": b, "v1_only": c, "p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
OUT["adopt_v3"] = bool(OUT["nested5_choose"]["balanced_accuracy"] > OUT["nested5_v1"]["balanced_accuracy"]
                       and OUT["lopo_v3"]["balanced_accuracy"] > OUT["lopo_v1"]["balanced_accuracy"])
for k in ["nested5_v1", "nested5_choose", "lopo_v1", "lopo_v3"]:
    v = OUT[k]; print(f"{k:15s} acc {v['accuracy']*100:.1f} bal {v['balanced_accuracy']*100:.1f} kappa {v['kappa']:.3f} HC {v['hc_sens']*100:.1f} PD {v['pd_sens']*100:.1f} HC->PD {v['hc_called_pd']} PD->HC {v['pd_called_hc']}", v.get("picks", ""))
print("within (v3):", {k: (round(w['sens']*100), round(w['spec']*100), round(w['auc'], 2)) for k, w in OUT["lopo_v3"]["pd_within"].items()})
print("McNemar v3 vs v1:", OUT["mcnemar_v3_vs_v1"], "ADOPT v3:", OUT["adopt_v3"])
json.dump(OUT, open(os.path.join(H, "andi_window_eval.json"), "w"), indent=2)
np.savez(os.path.join(H, "andi_agent_v3_lopo_oof.npz"), uid=uid, P=P3, pred=p3)
