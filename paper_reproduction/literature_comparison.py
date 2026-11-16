"""ANDI's results in the same form as published benchmarks on the same public cohorts (patient vs control, participant-
independent), for the Discussion comparison table. Uses the published leave-one-participant-out predictions of the five-class
agent (andi_agent_lopo_oof.npz): an upload counts as correct when a patient is assigned the cohort's disease or a control is
assigned HC (any other five-class decision counts as an error, so this is stricter than a binary classifier).
Output: literature_comparison.json"""
import os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

H = os.path.dirname(os.path.abspath(__file__))
V = np.load(os.path.join(H, "andi_agent_lopo_oof.npz"), allow_pickle=True)
y, p, P, g, coh, uid = V["y"], V["pred"], V["P"], V["sid"], V["cohort"], V["uid"]
DIS = {"AD_EC": 2, "PD_UCSD": 1, "PD_Iowa": 1, "PD_UNM": 1, "SZ_ASZED": 3}


def binary(mask, d):
    m = mask & (y != 4) & np.isin(y, [0, d])
    ok = ((y == d) & (p == d)) | ((y == 0) & (p == 0))
    s = P[:, d] / (P[:, d] + P[:, 0] + 1e-12)
    df = pd.DataFrame({"g": g[m], "y": (y[m] == d).astype(int), "s": s[m]}).groupby("g").mean()
    return {"n_uploads": int(m.sum()), "n_participants": int(len(df)), "accuracy": float(ok[m].mean()),
            "sensitivity": float(np.mean(p[m & (y == d)] == d)), "specificity": float(np.mean(p[m & (y == 0)] == 0)),
            "auc_participant": float(roc_auc_score(df.y, df.s))}


OUT = {k: binary(coh == k, d) for k, d in DIS.items()}
ucsd = coh == "PD_UCSD"
on = np.array(["ses-on" in u for u in uid]); off = np.array(["ses-off" in u for u in uid]); hc = np.array(["ses-hc" in u for u in uid])
OUT["PD_UCSD_ON_vs_HC"] = binary(ucsd & (on | hc), 1)
OUT["PD_UCSD_OFF_vs_HC"] = binary(ucsd & (off | hc), 1)
for k, v in OUT.items():
    print(f"{k:20s} n={v['n_uploads']:3d} ({v['n_participants']} pts) acc {v['accuracy']*100:5.1f} sens {v['sensitivity']*100:5.1f} spec {v['specificity']*100:5.1f} AUC {v['auc_participant']:.2f}")
json.dump(OUT, open(os.path.join(H, "literature_comparison.json"), "w"), indent=2)
