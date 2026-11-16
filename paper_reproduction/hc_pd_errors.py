"""
Where do the HC <-> PD errors of the ANDI agent (Fig. 3b) come from?
Recomputes the agent's leave-one-participant-out predictions exactly as andi_final_analysis.py does (checked against the
confusion matrix stored in andi_final.json), then breaks the HC/PD errors down by cohort and, for PD uploads, by
medication state; it also reports how well NHRN-PD's own P(PD) separates PD from HC inside each PD cohort.
Output: hc_pd_errors.json, andi_agent_lopo_oof.npz
"""
import os, json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(H, "..", "sample_data", "openneuro_extra"))
O = np.load(os.path.join(H, "andi_system_oof.npz"), allow_pickle=True)
R = pd.DataFrame([json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")]).set_index("uid").loc[O["uid"]].reset_index()
A = pd.DataFrame({
    "pd_p": R["nhrn_pd_p"].fillna(0.5), "pd_app": R.nhrn_pd_applicable.astype(int), "ad_p": R["nf_AD"].fillna(1 / 3),
    "cn_p": R["nf_CN"].fillna(1 / 3), "ftd_p": R["nf_FTD"].fillna(1 / 3), "nf_app": R.neuroformer_applicable.astype(int),
    "sz_p": R["spectra_sz_p"].fillna(0.5), "sz_app": R.spectra_sz_applicable.astype(int), "gate": R.gate,
    "log_sigma": np.log10(R.sigma + 1e-9), "h_spec": R.h_spec, "log_noise": np.log10(R.noise_hat + 1e-9), "log_nch": np.log2(R.n_ch),
    "line50": R.line50, "line60": R.line60, "hf_share": R.hf_share, "flat_frac": R.flat_frac, "clip_frac": R.clip_frac, "sd_spread": R.log_sd_spread})
prim = O["cohort"] != "SZ_FEP"
X, y, g, coh, gt = A.values.astype(float)[prim], O["y"][prim], O["sid"][prim], O["cohort"][prim], R.gate.values[prim]
uid = O["uid"][prim]
GB = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0)
P = np.zeros((len(y), 5))
for s in np.unique(g):
    te = g == s; m = GB().fit(X[~te], y[~te]); P[te][:, :] = 0
    Q = np.zeros((te.sum(), 5)); Q[:, m.classes_] = m.predict_proba(X[te]); P[te] = Q
p = P.argmax(1); p[gt == 0] = 4
cm = confusion_matrix(y, p, labels=range(5))
ref = np.array(json.load(open(os.path.join(H, "andi_final.json")))["agent_lopo"]["confusion"])
assert (cm == ref).all(), f"recomputed confusion differs from andi_final.json:\n{cm}\n{ref}"
print("recomputed predictions match Fig. 3b exactly")
np.savez(os.path.join(H, "andi_agent_lopo_oof.npz"), uid=uid, y=y, sid=g, cohort=coh, P=P, pred=p)

# medication state of PD uploads
med = {}
ps = pd.read_csv(os.path.join(DATA, "ds003490", "participants.tsv"), sep="\t").set_index("participant_id")
for u in uid:
    c, f = u.split("|")[0], u.split("|")[1]
    if c == "PD_UNM" and "ses-0" in f:
        sub, ses = f.split("_")[0], f.split("_")[1]
        if sub in ps.index and ps.loc[sub, "Group"] == "PD":
            med[u] = ps.loc[sub, "sess1_Med" if ses == "ses-01" else "sess2_Med"]
    elif c == "PD_UCSD" and ("ses-on" in f or "ses-off" in f):
        med[u] = "ON" if "ses-on" in f else "OFF"

out = {"hc_called_pd": {}, "pd_called_hc": {}, "hc_uploads": {}, "pd_uploads": {}}
for c in sorted(set(coh)):
    m = coh == c
    out["hc_uploads"][c] = int(np.sum(m & (y == 0))); out["pd_uploads"][c] = int(np.sum(m & (y == 1)))
    out["hc_called_pd"][c] = int(np.sum(m & (y == 0) & (p == 1))); out["pd_called_hc"][c] = int(np.sum(m & (y == 1) & (p == 0)))
pdc = np.isin(coh, ["PD_UCSD", "PD_Iowa", "PD_UNM"])
out["hc_called_pd_total"] = int(np.sum((y == 0) & (p == 1))); out["pd_called_hc_total"] = int(np.sum((y == 1) & (p == 0)))
out["hc_called_pd_in_pd_cohorts"] = int(np.sum(pdc & (y == 0) & (p == 1)))
out["hc_in_pd_cohorts"] = int(np.sum(pdc & (y == 0))); out["hc_outside_pd_cohorts"] = int(np.sum(~pdc & (y == 0)))
out["hc_outside_pd_cohorts_called_pd"] = int(np.sum(~pdc & (y == 0) & (p == 1)))
out["hc_outside_pd_cohorts_correct"] = int(np.sum(~pdc & (y == 0) & (p == 0)))
out["hc_in_pd_cohorts_correct"] = int(np.sum(pdc & (y == 0) & (p == 0)))
# medication
mm = {k: v for k, v in med.items()}
mu = np.array([mm.get(u, "") for u in uid])
for st in ["ON", "OFF"]:
    k = (mu == st) & (y == 1)
    out[f"pd_{st}_n"] = int(k.sum()); out[f"pd_{st}_called_hc"] = int(np.sum(k & (p == 0)))
# NHRN-PD alone, within each PD cohort (participant level)
auc = {}
for c in ["PD_UCSD", "PD_Iowa", "PD_UNM"]:
    m = (coh == c) & (y != 4)
    df = pd.DataFrame({"g": g[m], "y": (y[m] == 1).astype(int), "s": R["nhrn_pd_p"].values[prim][m]}).groupby("g").mean()
    auc[c] = float(roc_auc_score(df.y, df.s))
out["nhrn_alone_auc"] = auc
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(H, "hc_pd_errors.json"), "w"), indent=2)
