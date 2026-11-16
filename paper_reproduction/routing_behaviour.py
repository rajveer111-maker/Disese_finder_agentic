"""
Deterministic routing behaviour of the fixed A_top implementation (no Bedrock/Pinecone configured, so the
RAG branch uses local lexical retrieval). One real ds004504 recording (19 ch, 60 s) supplies the telemetry;
only the referral note varies. This documents behaviour; it is not a routing-accuracy estimate.
Also re-runs the full pipeline on one real PD, AD and HC recording to report the Virtual CMO outputs.
"""
import os, sys, json, glob
import numpy as np, mne
mne.set_log_level("ERROR"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import logging; logging.disable(logging.INFO)
from models.agentic_decision import AgenticDecisionSystem
from models.andi_pipeline import run_andi

raw = mne.io.read_raw("sample_data/AD_data/sub-001/eeg/sub-001_task-eyesclosed_eeg.set", preload=True); raw.pick("eeg")
fs = raw.info["sfreq"]; x = raw.get_data().T[: int(60 * fs)] * 1e6
from models.andi_pipeline import bedrock_configured
agent = AgenticDecisionSystem(use_rag=bedrock_configured())
print("RAG branch (Bedrock) configured:", bedrock_configured())
notes = [
    "Query Parkinson's disease: resting tremor and bradykinesia.",
    "Progressive memory loss over two years; query Alzheimer's disease.",
    "First-episode psychosis with auditory hallucinations.",
    "Routine EEG; healthy volunteer.",
    "Patient had headaches after a head injury.",
    "Tremor and memory decline; please assess.",
    "",
]
rows = []
for n in notes:
    d = agent.decide_model(x, "edf", n, fs=fs)
    rows.append({"note": n, "alpha_ambig": d["alpha_ambig"], "lambda_rag": d["lambda_rag"], "selected": d["selected_model"],
                 "tau_route": d["tau_route"], "gamma_guard": d["gamma_guard"]})
    print(f"{n[:58]:58s} alpha={d['alpha_ambig']:.2f} lam={d['lambda_rag']:.2f} -> {d['selected_model']:16s} tau={d['tau_route']:.2f} gamma={d['gamma_guard']}")

cases = [("PD (ds002778 sub-pd11, off)", "sample_data/PD_data/PD_DATA/PD/sub-pd11_ses-off_task-rest_eeg.bdf", "bdf", notes[0]),
         ("AD (ds004504 sub-001)", "sample_data/AD_data/sub-001/eeg/sub-001_task-eyesclosed_eeg.set", "set", notes[1]),
         ("CN (ds004504 sub-037)", "sample_data/AD_data/sub-037/eeg/sub-037_task-eyesclosed_eeg.set", "set", notes[3])]
cmo_rows = []
for name, f, ft, n in cases:
    r = mne.io.read_raw(f, preload=True); r.pick("eeg")
    o = run_andi(r.get_data().T * 1e6, r.info["sfreq"], r.ch_names, ft, n)
    c = o["cmo"]
    cmo_rows.append({"case": name, "routed": o["routing"]["selected_model"], "P": c["disease_probabilities"],
                     "delta_conflict": c["delta_conflict"], "gamma_guard": c["gamma_guard"],
                     "not_applicable": [k for k, v in o["results"].items() if not v.get("applicable")]})
    print(name, "->", o["routing"]["selected_model"], {k: round(v, 3) for k, v in c["disease_probabilities"].items()},
          "delta", c["delta_conflict"], "gamma", c["gamma_guard"])
json.dump({"routing": rows, "cmo": cmo_rows}, open(os.path.join(HERE, "routing_behaviour.json"), "w"), indent=2)
