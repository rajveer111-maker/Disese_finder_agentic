"""
Train the deployable ANDI arbiter (the "improved agent" of the paper) on all 764 evaluated uploads and save it to
Disese_finder_agentic-main/models/andi_arbiter.joblib, where models/andi_pipeline.py loads it.
Features are built with the pipeline's own arbiter_features(), and are checked to be identical to the features
used in andi_system_eval.py. Model: gradient boosting with the evaluated settings (chosen by the inner CV in every
outer fold). Performance estimates are the cross-validated ones in andi_system_results.json, not this final fit.
"""
import os, sys, json, datetime
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(H, ".."))
sys.path.insert(0, REPO)
from models.andi_pipeline import arbiter_features, ARBITER_FEATURES, FIVE_CLASSES, ARBITER_PATH

R = pd.DataFrame([json.loads(l) for l in open(os.path.join(H, "andi_system_raw.jsonl"), encoding="utf-8")])
R = R[R.label.isin(FIVE_CLASSES)].reset_index(drop=True)
R = R[R.cohort != "SZ_FEP"].reset_index(drop=True)   # ds003944 is the external test cohort: never used for training
X = np.vstack([arbiter_features({k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}) for r in R.to_dict("records")])
y = R.label.map(FIVE_CLASSES.index).values

# identical to the evaluation features (andi_system_eval.py)
F = pd.DataFrame({
    "pd_p": R["nhrn_pd_p"].fillna(0.5), "pd_app": R.nhrn_pd_applicable.astype(int), "ad_p": R["nf_AD"].fillna(1 / 3),
    "cn_p": R["nf_CN"].fillna(1 / 3), "ftd_p": R["nf_FTD"].fillna(1 / 3), "nf_app": R.neuroformer_applicable.astype(int),
    "sz_p": R["spectra_sz_p"].fillna(0.5), "sz_app": R.spectra_sz_applicable.astype(int), "gate": R.gate,
    "log_sigma": np.log10(R.sigma + 1e-9), "h_spec": R.h_spec, "log_noise": np.log10(R.noise_hat + 1e-9), "log_nch": np.log2(R.n_ch),
    "line50": R.line50, "line60": R.line60, "hf_share": R.hf_share, "flat_frac": R.flat_frac, "clip_frac": R.clip_frac,
    "sd_spread": R.log_sd_spread})[ARBITER_FEATURES].values.astype(float)
assert np.allclose(X, F), "pipeline features differ from evaluated features"
print(f"features verified identical to evaluation ({X.shape[0]} uploads x {X.shape[1]} features)")

model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0).fit(X, y)
res = json.load(open(os.path.join(H, "andi_final.json")))["agent_lopo"]
card = {"classes": FIVE_CLASSES, "features": ARBITER_FEATURES, "trained": datetime.date.today().isoformat(),
        "n_uploads": int(len(y)), "n_participants": len({("AD" if c.startswith("AD_") else c, s.split(":")[-1]) for c, s in zip(R.cohort, R.sid)}), "cohorts": sorted(R.cohort.unique().tolist()),
        "validation": "leave-one-participant-out on the six primary cohorts", "cv_accuracy": res["accuracy"],
        "cv_balanced_accuracy": res["balanced_accuracy"], "cv_kappa": res["kappa"], "external_test_cohort": "ds003944 (not used for training)",
        "note": "Trained on uploads from the six primary cohorts listed; recalibrate with local labelled data before use at a new site. "
                "Research prototype, not a medical device."}
joblib.dump({"model": model, **card}, ARBITER_PATH)
json.dump(card, open(ARBITER_PATH.replace(".joblib", "_card.json"), "w"), indent=2)
print(f"saved {ARBITER_PATH} (+ _card.json); training-set accuracy {np.mean(model.predict(X) == y)*100:.1f}% (not a performance estimate)")
