# Reproducing the paper's results

Scripts and result files behind every number, table, and figure of the ANDI manuscript. The result files are included,
so the numbers can be checked without the EEG data.

## Data
Public EEG cohorts (not included, about 17 GB), placed under `sample_data/` as the scripts expect:
OpenNeuro ds004504, ds006036, ds002778, ds004584, ds003490, ds003944, and ASZED-153 (Zenodo 10.5281/zenodo.14178398).

## Run order (from this folder)
| Script | Output |
|---|---|
| `andi_system_extract.py` | runs ANDI (released weights) on every 60-s upload and corrupted copy -> `andi_system_raw.jsonl` |
| `andi_system_eval.py` | participant-grouped folds and labels -> `andi_system_oof.npz` |
| `upload_eeg_features.py` | 216 spectral features per upload (monolithic baseline) -> `upload_eeg_features.npz` |
| `andi_final_analysis.py` | leave-one-participant-out, nested 5-fold, repeated CV, ablation, monolithic baseline, external cohort, Fig. 3 -> `andi_final.json` |
| `hc_pd_errors.py` | origin of the HC-PD errors in Fig. 3 -> `hc_pd_errors.json` |
| `andi_hcpd_clinical.py` | HC-PD improvement test (EEG features) and clinical analysis -> `andi_hcpd_clinical.json` |
| `nhrn_window_features.py`, `andi_window_eval.py` | NHRN-PD window-level outputs and their HC-PD test -> `andi_window_eval.json` |
| `literature_comparison.py` | ANDI per cohort in the form of published benchmarks (Discussion table) -> `literature_comparison.json` |
| `gate_evaluation.py`, `gate_60hz.py`, `ablation_safeguards.py`, `routing_behaviour.py`, `pipeline_latency.py`, `worked_example.py` | quality gate, safeguards, routing, latency, Table I |
| `train_arbiter.py` | trains the arbiter shipped in `models/andi_arbiter.joblib` |
| `test_pipeline_fiveclass.py` | end-to-end test of the application pipeline |

Arbiter validation is participant-grouped (leave-one-participant-out / 5-fold CV): a person's uploads are never split between arbiter training and test. Note that the frozen specialist checkpoints (`nhrn_best.pt` trained across PD-UCSD, PD-Iowa, and PD-UNM; `best_model.h5` on AD-EC; `best_model.pt` on ASZED-153) were originally trained on the six primary cohorts; the four external cohorts (`PD-TelAviv ds007526`, `AD-Tehran ds003800`, `FEP-1 ds003944`, and `FEP-2 ds003947`) were completely unseen during both specialist and primary-arbiter training. Run `external_rigorous_stats.py` to reproduce the strict subject-wise nested 5-fold `StratifiedGroupKFold` unseen-site local-calibration metrics (`external_rigorous_stats.json`).
