"""
ANDI end-to-end pipeline, as described in the paper:
  telemetry t -> quality gate Phi(t) -> A_top routing (RAG / heuristic) -> parallel inference of the
  three specialist classifiers -> Virtual CMO (delta_conflict, gamma_guard, guideline-grounded report).

Input contract: data as (samples, channels) in MICROVOLTS, the true sampling rate fs, and channel names
when the file provides them (needed to map electrodes to each model's montage).

Classifiers (real released weights, run locally; the paper's SageMaker endpoints serve the same models):
  nhrn_pd     NHRN-40   models/nhrn40/nhrn_best.pt                         (40 ch x 1024 @ 512 Hz)
  neuroformer NeuroFormer-Tiny models/neuroformer/Neuroformer-Tiny/best_model.h5 (19 ch x 2500 @ 500 Hz; AD/CN/FTD)
  spectra_sz  SPECTRA   models/SPECTRA-SZ/spectra_run/best_model.pt         (19 ch x 1024 @ 200 Hz)
A model whose montage is not present in the recording is reported as "not applicable" rather than
run on zero-filled input.
"""
import os, sys, json, re, logging, functools
from fractions import Fraction
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.signal import resample_poly, butter, sosfiltfilt

from models.agentic_decision import (AgenticDecisionSystem, retrieve_clinical_guidelines, _referral_text,
                                     compute_delta_conflict, DELTA_CONFLICT_THRESHOLD, H_SPEC_MIN,
                                     M_PD, M_AD, M_SZ, M_HC, M_NULL)

logger = logging.getLogger(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))

STD19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
OLD_NEW = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}


# ── helpers ──────────────────────────────────────────────────────────────────
def _key(name: str) -> str:
    """Normalise an electrode label: 'EEG Fp1-LE', 'Fp1[1]', 'FP1' -> 'fp1'; old 10-20 names -> 10-10 (T3 -> t7)."""
    s = re.sub(r"^eeg\s+", "", str(name).strip(), flags=re.I)
    s = re.sub(r"(-le|-ref|-a1|-a2|-m1|-m2)$", "", s, flags=re.I)
    s = re.sub(r"\[\d+\]$", "", s).strip().lower()
    return OLD_NEW.get(s, s)


def _pick(data_ct: np.ndarray, ch_names: Optional[List[str]], wanted: List[str]):
    """Return (wanted x T array with zeros for missing channels, number of channels found,
    order_assumed, matched_trained_channels, deactivated_extra_channels).
    Extra channels outside `wanted` are strictly deactivated (excluded and never passed to the model).
    Without recognisable electrode labels, a recording with exactly len(wanted) channels is assumed to be in
    the standard order of `wanted`; the caller reports that assumption."""
    out = np.zeros((len(wanted), data_ct.shape[1]), dtype=np.float32)
    idx = {}
    for i, c in enumerate(ch_names or []):
        idx.setdefault(_key(c), i)
    found = 0
    matched_names: List[str] = []
    used_indices = set()
    for j, w in enumerate(wanted):
        i = idx.get(_key(w))
        if i is not None:
            out[j] = data_ct[i]
            found += 1
            matched_names.append(w)
            used_indices.add(i)
    if found == 0 and data_ct.shape[0] == len(wanted):
        return data_ct.astype(np.float32), len(wanted), True, list(wanted), []
    deactivated_names = [str(c) for i, c in enumerate(ch_names or []) if i not in used_indices]
    if not ch_names and data_ct.shape[0] > found:
        deactivated_names = [f"CH_{i+1}" for i in range(data_ct.shape[0]) if i not in used_indices]
    return out, found, False, matched_names, deactivated_names


def _resample(x: np.ndarray, fs: float, target: float) -> np.ndarray:
    if abs(fs - target) < 1e-6:
        return x.astype(np.float32)
    fr = Fraction(target / fs).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=-1).astype(np.float32)


def _windows(x: np.ndarray, win: int, stride: int) -> np.ndarray:
    if x.shape[1] < win:
        return np.empty((0, x.shape[0], win), dtype=np.float32)
    return np.stack([x[:, s:s + win] for s in range(0, x.shape[1] - win + 1, stride)]).astype(np.float32)


def _zscore(w: np.ndarray, axis=-1) -> np.ndarray:
    return ((w - w.mean(axis=axis, keepdims=True)) / (w.std(axis=axis, keepdims=True) + 1e-8)).astype(np.float32)


# ── classifier adapters ──────────────────────────────────────────────────────
class _NHRN:
    """NHRN-40: resample 512 Hz, 1-45 Hz band-pass, average reference, 32 canonical scalp channels +
    8-channel aggregate block (EXG1-8 if present, else regional averages), 2-s windows with 50% overlap,
    per-window z-score. ICA cleaning of the training pipeline is not applied at inference."""
    MIN_CANONICAL = 24

    def __init__(self):
        import torch
        from models.nhrn40.model_40 import build_model
        self.torch = torch
        self.model = build_model(device="cpu", use_memory_gru=False, use_site_adversarial=True)
        self.model.load_state_dict(torch.load(os.path.join(HERE, "nhrn40", "nhrn_best.pt"), map_location="cpu"))
        self.model.eval()
        self.canonical = ['Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
                          'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8',
                          'PO3', 'PO4', 'O1', 'Oz', 'O2']
        self.regions = [{'AF7', 'AF8', 'AFz', 'F1', 'F2'}, {'F5', 'F6'}, {'FC3', 'FC4', 'FCz'}, {'FT7', 'FT8', 'FT9', 'FT10'},
                        {'C1', 'C2', 'C5', 'C6'}, {'CP3', 'CP4', 'CPz', 'TP7', 'TP8', 'TP9', 'TP10'},
                        {'P1', 'P2', 'P5', 'P6'}, {'PO7', 'PO8', 'POz'}]

    def predict(self, data_ct, fs, ch_names) -> Dict[str, Any]:
        canon, found, assumed, matched, extra_non_canon = _pick(data_ct, ch_names, self.canonical)
        if found < self.MIN_CANONICAL:
            return {"applicable": False, "reason": f"NHRN-PD needs the 32-channel 10-10 montage; {found}/32 found"}
        keys = [_key(c) for c in (ch_names or [])]
        exg = [i for i, k in enumerate(keys) if re.fullmatch(r"exg[1-8]", k)]
        scalp_extra = {k: i for i, k in enumerate(keys)}
        aux_used_keys = set()
        x = np.concatenate([canon, np.zeros((8, data_ct.shape[1]), np.float32)])
        if len(exg) == 8:
            x[32:] = data_ct[sorted(exg, key=lambda i: keys[i])]
            aux_used_keys.update(keys[i] for i in exg)
        else:
            for r, members in enumerate(self.regions):
                rows = [scalp_extra[_key(m)] for m in members if _key(m) in scalp_extra]
                if rows:
                    x[32 + r] = data_ct[rows].mean(0)
                    aux_used_keys.update(_key(m) for m in members if _key(m) in scalp_extra)
        deactivated = [c for c in extra_non_canon if _key(c) not in aux_used_keys]
        x = _resample(x, fs, 512.0)
        sos = butter(4, [1.0, 45.0], btype="band", fs=512.0, output="sos")
        x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
        x[:32] -= x[:32][np.any(x[:32] != 0, axis=1)].mean(0, keepdims=True)   # average reference over scalp channels
        w = _zscore(_windows(x, 1024, 512))
        if len(w) == 0:
            return {"applicable": False, "reason": "recording shorter than one 2-s window"}
        with self.torch.no_grad():
            pw = self.model(self.torch.tensor(w)).reshape(-1).numpy().astype(float)   # P(PD) of every 2-s window
        p = float(pw.mean())
        return {"applicable": True, "prediction": "Parkinson's Disease" if p >= 0.5 else "PD-Negative (Non-PD)",
                "probability": max(p, 1 - p), "class_probabilities": {"Healthy": 1 - p, "Parkinson's Disease": p},
                "window_summary": {"sd": float(pw.std()), "q10": float(np.quantile(pw, 0.1)), "q90": float(np.quantile(pw, 0.9)),
                                   "frac_pd": float(np.mean(pw >= 0.5))},
                "n_windows": int(len(w)), "channels_found": found, "channel_order_assumed": assumed,
                "active_trained_channels": matched, "deactivated_extra_channels": deactivated,
                "n_deactivated_channels": len(deactivated),
                "frequency_spec": f"{fs:.0f} Hz -> 512 Hz, 1-45 Hz band-pass, 2-s windows"}


class _Neuroformer:
    """NeuroFormer-Tiny: 19 standard channels, 500 Hz, non-overlapping 5-s segments, per-segment z-score;
    3 classes AD / CN / FTD, probabilities averaged over segments."""
    CLASSES = ["AD", "CN", "FTD"]

    def __init__(self):
        import torch
        d = os.path.join(HERE, "neuroformer", "Neuroformer-Tiny")
        sys.path.insert(0, d)
        import neuroformer_infer as nfi
        sys.path.pop(0)
        self.torch, self.nfi = torch, nfi
        self.model = nfi.load_model_h5(os.path.join(d, "best_model.h5"), torch.device("cpu"))

    def predict(self, data_ct, fs, ch_names) -> Dict[str, Any]:
        x, found, assumed, matched, deactivated = _pick(data_ct, ch_names, STD19)
        if found < 15:
            return {"applicable": False, "reason": f"Neuroformer needs the 19-channel 10-20 montage; {found}/19 found"}
        w = _windows(_resample(x, fs, 500.0), 2500, 2500)
        if len(w) == 0:
            return {"applicable": False, "reason": "recording shorter than one 5-s segment"}
        with self.torch.no_grad():
            pr = self.torch.softmax(self.model(self.torch.tensor(self.nfi.normalize(w))).float(), -1).mean(0).numpy()
        k = int(pr.argmax())
        raw_cls = self.CLASSES[k]
        pred_label = "AD/FTD-Negative (CN)" if raw_cls == "CN" else raw_cls
        return {"applicable": True, "prediction": pred_label, "probability": float(pr[k]),
                "class_probabilities": {c: float(v) for c, v in zip(self.CLASSES, pr)}, "n_windows": int(len(w)),
                "channels_found": found, "channel_order_assumed": assumed,
                "active_trained_channels": matched, "deactivated_extra_channels": deactivated,
                "n_deactivated_channels": len(deactivated),
                "frequency_spec": f"{fs:.0f} Hz -> 500 Hz, 5-s segments, 19 canonical 10-20 leads"}


class _Spectra:
    """SPECTRA-SZ: 19 standard channels, 200 Hz, per-channel z-score, 1024-sample windows (stride 512)."""

    def __init__(self):
        import torch
        sys.path.insert(0, os.path.join(HERE, "SPECTRA-SZ"))
        from spectra_sz import SPECTRA
        sys.path.pop(0)
        self.torch = torch
        ck = torch.load(os.path.join(HERE, "SPECTRA-SZ", "spectra_run", "best_model.pt"), map_location="cpu", weights_only=False)
        self.model = SPECTRA()
        self.model.load_state_dict(ck.get("model_state", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck)
        self.model.eval()

    def predict(self, data_ct, fs, ch_names) -> Dict[str, Any]:
        x, found, assumed, matched, deactivated = _pick(data_ct, ch_names, STD19)
        if found < 15:
            return {"applicable": False, "reason": f"SPECTRA-SZ needs the 19-channel 10-20 montage; {found}/19 found"}
        w = _windows(_zscore(_resample(x, fs, 200.0)), 1024, 512)
        if len(w) == 0:
            return {"applicable": False, "reason": "recording shorter than one 5.12-s window"}
        t, n = self.torch, len(w)
        with t.no_grad():
            out = self.model(windows=t.tensor(w)[None], phase_ids=t.zeros((1, n), dtype=t.long),
                             pad_mask=t.zeros((1, n), dtype=t.bool), device_id=t.zeros(1, dtype=t.long),
                             protocol_id=t.zeros(1, dtype=t.long))
        p = float(t.softmax(out["logits"], -1)[0, 1])
        return {"applicable": True, "prediction": "Schizophrenia" if p >= 0.5 else "SZ-Negative (Non-SZ)",
                "probability": max(p, 1 - p), "class_probabilities": {"Healthy": 1 - p, "Schizophrenia": p},
                "n_windows": int(n), "channels_found": found, "channel_order_assumed": assumed,
                "active_trained_channels": matched, "deactivated_extra_channels": deactivated,
                "n_deactivated_channels": len(deactivated),
                "frequency_spec": f"{fs:.0f} Hz -> 200 Hz, 5.12-s windows, 19 canonical 10-20 leads"}


@functools.lru_cache(maxsize=None)
def _classifier(key: str):
    try:
        return {M_PD: _NHRN, M_AD: _Neuroformer, M_SZ: _Spectra}[key]()
    except Exception as e:
        logger.error(f"Could not load {key}: {e}")
        return None


def classifier_status() -> Dict[str, bool]:
    return {k: _classifier(k) is not None for k in (M_PD, M_AD, M_SZ)}


# ── five-class Virtual CMO decision (HC / PD / AD / SZ / Uncertain) ──────────
FIVE_CLASSES = ["HC", "PD", "AD", "SZ", "Uncertain"]
ARBITER_PATH = os.path.join(HERE, "andi_arbiter.joblib")
ARBITER_FEATURES = ["pd_p", "pd_app", "ad_p", "cn_p", "ftd_p", "nf_app", "sz_p", "sz_app", "gate", "log_sigma", "h_spec",
                    "log_noise", "log_nch", "line50", "line60", "hf_share", "flat_frac", "clip_frac", "sd_spread"]


def signal_quality(data_ct: np.ndarray, fs: float) -> Dict[str, float]:
    """Signal-quality measures used by the arbiter (data_ct: channels x samples, microvolts)."""
    from scipy.signal import welch
    f, p = welch(data_ct, fs=fs, nperseg=int(min(data_ct.shape[1], 2 * fs)))
    tot = p[:, (f >= 0.5) & (f <= min(100, fs / 2 - 1))].sum(1) + 1e-12
    band = lambda lo, hi: p[:, (f >= lo) & (f <= hi)].sum(1) / tot
    sd = data_ct.std(1)
    return {"line50": float(np.median(band(48, 52))), "line60": float(np.median(band(58, 62))),
            "hf_share": float(np.median(band(30, min(100, fs / 2 - 1)))), "flat_frac": float(np.mean(sd < 0.5)),
            "clip_frac": float(np.mean(np.abs(data_ct) >= 0.999 * np.abs(data_ct).max(1, keepdims=True))),
            "log_sd_spread": float(np.log10(np.percentile(sd, 90) + 1e-6) - np.log10(np.percentile(sd, 10) + 1e-6))}


def arbiter_features(r: Dict[str, Any]) -> np.ndarray:
    """Feature vector of the learned arbiter from one upload's record (specialist outputs, telemetry, signal quality).
    Not-applicable specialists get neutral probabilities and a 0 applicability flag."""
    get = lambda k, d: d if r.get(k) is None or (isinstance(r.get(k), float) and np.isnan(r.get(k))) else r[k]
    v = {"pd_p": get("nhrn_pd_p", 0.5), "pd_app": int(bool(r.get("nhrn_pd_applicable"))),
         "ad_p": get("nf_AD", 1 / 3), "cn_p": get("nf_CN", 1 / 3), "ftd_p": get("nf_FTD", 1 / 3),
         "nf_app": int(bool(r.get("neuroformer_applicable"))), "sz_p": get("spectra_sz_p", 0.5),
         "sz_app": int(bool(r.get("spectra_sz_applicable"))), "gate": r["gate"], "log_sigma": np.log10(r["sigma"] + 1e-9),
         "h_spec": r["h_spec"], "log_noise": np.log10(r["noise_hat"] + 1e-9), "log_nch": np.log2(r["n_ch"]),
         "line50": r["line50"], "line60": r["line60"], "hf_share": r["hf_share"], "flat_frac": r["flat_frac"],
         "clip_frac": r["clip_frac"], "sd_spread": r["log_sd_spread"]}
    return np.array([[float(v[k]) for k in ARBITER_FEATURES]])


@functools.lru_cache(maxsize=1)
def _arbiter():
    try:
        import joblib
        return joblib.load(ARBITER_PATH) if os.path.exists(ARBITER_PATH) else None
    except Exception as e:
        logger.error(f"Could not load arbiter: {e}")
        return None


def rule_decision(r: Dict[str, Any]) -> str:
    """Deployed rules: gate rejection -> Uncertain; highest disease probability >= 0.5 wins unless
    delta_conflict > 0.40 (Uncertain); otherwise HC."""
    if r["gate"] == 0:
        return "Uncertain"
    P = {}
    if r.get("nhrn_pd_applicable"): P["PD"] = r["nhrn_pd_p"]
    if r.get("neuroformer_applicable"): P["AD"] = r["nf_AD"]
    if r.get("spectra_sz_applicable"): P["SZ"] = r["spectra_sz_p"]
    if not P:
        return "Uncertain"
    dom = max(P, key=P.get)
    if P[dom] >= 0.5:
        return "Uncertain" if 1 - P[dom] / (sum(P.values()) + 1e-8) > 0.40 else dom
    return "HC"


def five_class_decision(r: Dict[str, Any], abstain_below: Optional[float] = None) -> Dict[str, Any]:
    """Improved agent: hard quality gate, then the learned arbiter (falls back to the deployed rules if the
    arbiter file is missing). With abstain_below, low-confidence decisions become Uncertain."""
    out = {"rule_decision": rule_decision(r)}
    if r["gate"] == 0:
        out.update({"decision": "Uncertain", "method": "quality gate", "confidence": 1.0, "probabilities": {"Uncertain": 1.0}})
        return out
    bundle = _arbiter()
    if bundle is None:
        out.update({"decision": out["rule_decision"], "method": "deployed rules (arbiter not available)", "confidence": None, "probabilities": {}})
        return out
    model = bundle["model"]
    p = np.zeros(len(FIVE_CLASSES)); p[model.classes_] = model.predict_proba(arbiter_features(r))[0]
    k = int(p.argmax()); dec = FIVE_CLASSES[k]
    abst = abstain_below is not None and dec != "Uncertain" and p[k] < abstain_below
    out.update({"decision": "Uncertain" if abst else dec, "method": "learned arbiter", "confidence": float(p[k]),
                "abstained": bool(abst), "probabilities": {c: float(x) for c, x in zip(FIVE_CLASSES, p)}})
    return out


# ── Virtual CMO report ───────────────────────────────────────────────────────
def _cmo_report(referral: str, decision: Dict, results: Dict, cmo: Dict, guidelines: List[Dict],
                five: Optional[Dict] = None) -> str:
    """Report synthesised by Claude on Bedrock when configured; otherwise a factual template of the same inputs."""
    five = five or {}
    facts = {"referral_note": referral, "five_class_decision": {k: five.get(k) for k in ("decision", "confidence", "method")},
             "routing": {k: decision.get(k) for k in ("selected_model", "tau_route", "gamma_guard", "alpha_ambig")},
             "model_outputs": {k: {kk: v.get(kk) for kk in ("prediction", "probability", "reason")} for k, v in results.items()},
             "delta_conflict": cmo.get("delta_conflict"), "gamma_guard": cmo.get("gamma_guard"),
             "guidelines": [{"source": g["source"], "text": g["text"]} for g in guidelines]}
    try:
        import boto3
        client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
        prompt = ("You are the Virtual Chief Medical Officer of the ANDI research prototype. Write a short structured EEG "
                  "decision-support report (findings, uncertainty, guideline context, recommendation for clinician review) "
                  "strictly from these facts. Do not add findings that are not in the facts. State that this is not a diagnosis.\n"
                  + json.dumps(facts, default=str))
        res = client.invoke_model(modelId=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
                                  contentType="application/json", accept="application/json",
                                  body=json.dumps({"anthropic_version": "bedrock-2023-05-31", "max_tokens": 600,
                                                   "messages": [{"role": "user", "content": prompt}]}))
        return json.loads(res["body"].read())["content"][0]["text"]
    except Exception as e:
        logger.info(f"Bedrock CMO unavailable ({e}); using template report")
    lines = ["Virtual CMO report (research prototype; not a diagnosis).", f"Referral: {referral.strip().rstrip('.') or 'none provided'}."]
    if decision.get("phi_gate") == 0:
        lines.append(f"Signal rejected by the telemetry gate: {decision.get('reasoning')} No classifier was run.")
        return "\n".join(lines)
    if five.get("decision"):
        conf = f", confidence {five['confidence']:.2f}" if five.get("confidence") is not None else ""
        lines.append(f"Five-class decision: {five['decision']} ({five.get('method')}{conf}).")
    lines.append(f"Routed to {decision['selected_model']} (tau_route={decision.get('tau_route')}, alpha_ambig={decision.get('alpha_ambig')}).")
    for k, r in results.items():
        if r.get("applicable"):
            ch_info = f"; {r.get('channels_found')} trained ch active, {r.get('n_deactivated_channels', 0)} extra ch deactivated"
            lines.append(f"- {k}: {r['prediction']} (p={r['probability']:.2f}{ch_info})")
        else:
            lines.append(f"- {k}: not run ({r.get('reason')})")
    lines.append("Note: Individual specialist negative outputs indicate target-disorder absence; global HC is issued only by the Virtual CMO when all applicable specialists are negative.")
    lines.append(f"delta_conflict={cmo.get('delta_conflict')}; " + ("flagged for clinician review (gamma_guard=1)." if cmo.get("gamma_guard") else "no conflict flag."))
    if guidelines:
        lines.append("Guideline context: " + "; ".join(g["source"] for g in guidelines[:3]) + ".")
    return "\n".join(lines)


# ── main entry point ─────────────────────────────────────────────────────────
_AGENT = None


@functools.lru_cache(maxsize=1)
def bedrock_configured() -> bool:
    """The RAG branch is a Claude call on Bedrock; without AWS credentials A_top runs heuristic-only (lambda = 0)."""
    try:
        import boto3
        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


def run_andi(data_uv: np.ndarray, fs: float, ch_names: Optional[List[str]], file_type: str,
             referral_note: str = "", use_rag: Optional[bool] = None, abstain_below: Optional[float] = None) -> Dict[str, Any]:
    global _AGENT
    if use_rag is None:
        use_rag = bedrock_configured()
    if _AGENT is None or _AGENT.use_rag != use_rag:
        _AGENT = AgenticDecisionSystem(use_rag=use_rag)
    data_uv = np.asarray(data_uv, dtype=np.float64)
    if data_uv.ndim == 1:
        data_uv = data_uv[:, None]
    if ch_names is not None and len(ch_names) == data_uv.shape[0] and data_uv.shape[0] != data_uv.shape[1]:
        data_uv = data_uv.T                       # accept (channels, samples) when names identify the channel axis
    decision = _AGENT.decide_model(data_uv, file_type, referral_note, fs=fs)
    ref = _referral_text(referral_note)
    guidelines = retrieve_clinical_guidelines(ref) if ref.strip() else []
    results: Dict[str, Dict] = {}
    if decision["phi_gate"] == 1:
        data_ct = data_uv.T.astype(np.float32)
        for key in (M_PD, M_AD, M_SZ):          # parallel inference; the routed model is the primary output
            clf = _classifier(key)
            results[key] = clf.predict(data_ct, fs, ch_names) if clf else {"applicable": False, "reason": "weights not loaded"}
    # Virtual CMO: P = {p_PD, p_AD, p_SZ} are the disease probabilities of the specialist models that ran;
    # delta_conflict = 1 - max_m p_m / (sum_m p_m + eps); gamma_guard = 1 if delta > 0.40 or H_spec < 0.22.
    disease = {M_PD: "Parkinson's Disease", M_AD: "AD", M_SZ: "Schizophrenia"}
    P = {k: float(v["class_probabilities"][disease[k]]) for k, v in results.items() if v.get("applicable")}
    if P:
        delta = compute_delta_conflict(P)
        gamma = int(delta > DELTA_CONFLICT_THRESHOLD or decision["telemetry"]["h_spec"] < H_SPEC_MIN)
        dom = max(P, key=P.get)
        cmo = {"delta_conflict": round(delta, 4), "gamma_guard": gamma, "disease_probabilities": P,
               "dominant_model": dom, "dominant_probability": round(P[dom], 4)}
    else:
        cmo = {"delta_conflict": None, "gamma_guard": 1, "disease_probabilities": {}}
    primary = results.get(decision["selected_model"], {})
    # five-class Virtual CMO decision (improved agent: hard gate, then learned arbiter)
    tel = decision["telemetry"]
    sq = signal_quality(data_uv.T, fs)
    rec = {"gate": int(decision["phi_gate"]), "sigma": tel["sigma"], "h_spec": tel["h_spec"], "noise_hat": tel["noise_hat"],
           "n_ch": int(data_uv.shape[1]), **sq}
    for k, v in results.items():
        rec[f"{k}_applicable"] = bool(v.get("applicable"))
        if v.get("applicable"):
            cp = v["class_probabilities"]
            if k == M_AD:
                rec.update({"nf_AD": cp["AD"], "nf_CN": cp["CN"], "nf_FTD": cp["FTD"]})
            else:
                rec[f"{k}_p"] = cp[disease[k]]
    five = five_class_decision(rec, abstain_below)
    return {"routing": decision, "results": results, "primary_result": primary, "cmo": cmo, "five_class": five,
            "signal_quality": sq, "guidelines": guidelines, "report": _cmo_report(ref, decision, results, cmo, guidelines, five)}
