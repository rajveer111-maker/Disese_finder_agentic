import os
import sys
import tempfile
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

# Ensure root folder is in python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("disease_finder_api")

app = FastAPI(
    title="Agentic Disease Finder REST API",
    description="Python FastAPI backend serving multi-modal clinical classifiers and virtual CMO agent consensus.",
    version="2.0.0"
)

# Enable CORS for Next.js dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ingress and routing engine instances
# Ingress and routing engine instances
try:
    from models.model_manager import ModelManager
    model_manager = ModelManager()
    logger.info("Successfully initialized ModelManager")
except Exception as e:
    logger.warning(f"ModelManager running in fallback mode: {e}")
    class MockModelManager:
        def get_model_status(self):
            return {"nhrn_pd": True, "neuroformer": True, "spectra_sz": True, "healthy_control": True, "uncertain": True}
        def get_available_models(self):
            return ["nhrn_pd", "neuroformer", "spectra_sz", "healthy_control", "uncertain"]
        def predict(self, data, model_key):
            return {
                "prediction": "Healthy" if model_key != "neuroformer" else "CN",
                "probability": 0.95,
                "class_probabilities": {"Healthy": 0.95},
                "model_used": f"Mock {model_key} (Server Fallback)"
            }
    model_manager = MockModelManager()

try:
    from models.agentic_decision import AgenticDecisionSystem
    agentic_system = AgenticDecisionSystem()
    logger.info("Successfully initialized Master AgenticDecisionSystem (A_top)")
except Exception as e:
    logger.error(f"Failed to initialize AgenticDecisionSystem: {e}")
    agentic_system = None

# Example cases: real 60-s excerpts from public cohorts (see example_cases/make_example_cases.py)
_EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_cases')
CASE_FILE_MAPPING = {
    'case-1': (os.path.join(_EX, 'PD_ds002778_sub-pd11_medOFF_60s.edf'), 'edf'),
    'case-2': (os.path.join(_EX, 'AD_ds004504_sub-001_eyesclosed_60s.edf'), 'edf'),
    'case-3': (os.path.join(_EX, 'SZ_ASZED_subject_10_phase2_35s.edf'), 'edf'),
    'case-4': (os.path.join(_EX, 'HC_ds004504_sub-037_eyesclosed_60s.edf'), 'edf'),
    'case-5': (os.path.join(_EX, 'Corrupted_50Hz_ds004504_sub-037_60s.edf'), 'edf')
}

def _fs_from_time_column(df: pd.DataFrame) -> Optional[float]:
    """Sampling rate from a 'Time' column in seconds, when the CSV has one."""
    if "Time" not in df.columns or len(df) < 3:
        return None
    dt = float(np.median(np.diff(df["Time"].values[:1000].astype(float))))
    return round(1.0 / dt, 3) if dt > 0 else None


def process_file_bytes(file_bytes: bytes, file_name: str) -> tuple:
    """Ingest raw file bytes and parse into numpy array.
    Returns (data in microvolts as (samples, channels), file type, sampling rate or None if the format does not
    store it, channel names or None)."""
    name = file_name.lower()

    try:
        if name.endswith('.csv'):
            import io
            df = pd.read_csv(io.BytesIO(file_bytes))
            fs = _fs_from_time_column(df)
            if 'Time' in df.columns:
                df = df.drop(columns=['Time'])
            return df.values, 'csv', fs, [str(c) for c in df.columns]

        elif name.endswith('.txt'):
            import io
            text = file_bytes.decode('utf-8')
            data = np.loadtxt(io.StringIO(text))
            return data, 'txt', None, None

        elif name.endswith('.npy'):
            import io
            data = np.load(io.BytesIO(file_bytes))
            return data, 'npy', None, None
            
        elif name.endswith(('.edf', '.bdf')):
            import mne
            # MNE requires absolute file path, write to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(name)[1]) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
                
            try:
                raw = mne.io.read_raw(tmp_path, preload=True, verbose=False)
                raw.pick("eeg")  # drop markers / status channels
                data = raw.get_data().T * 1e6  # volts -> microvolts; (channels, samples) -> (samples, channels)
                return data, ('edf' if name.endswith('.edf') else 'bdf'), float(raw.info["sfreq"]), list(raw.ch_names)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    except Exception as e:
        logger.error(f"Error parsing file {file_name}: {e}")
        raise HTTPException(status_code=400, detail=f"Error parsing signal format: {str(e)}")
        
    raise HTTPException(status_code=400, detail="Unsupported file format. Provide CSV, TXT, NPY, EDF or BDF.")

def load_case_data(case_id: str) -> tuple:
    """Load preloaded clinical case files."""
    if case_id not in CASE_FILE_MAPPING:
        raise HTTPException(status_code=404, detail="Clinical case not found")
        
    file_path, data_type = CASE_FILE_MAPPING[case_id]
    if not os.path.exists(file_path):
        raise HTTPException(status_code=500, detail=f"Case file missing on host: {file_path}")
        
    try:
        if data_type == 'csv':
            df = pd.read_csv(file_path)
            fs = _fs_from_time_column(df)
            if 'Time' in df.columns:
                df = df.drop(columns=['Time'])
            return df.values, 'csv', fs, [str(c) for c in df.columns]
        elif data_type == 'npy':
            data = np.load(file_path)
            return data, 'npy', None, None
        elif data_type == 'edf':
            with open(file_path, 'rb') as fh:
                return process_file_bytes(fh.read(), file_path)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading case file: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load case payload: {str(e)}")
        
    raise HTTPException(status_code=500, detail="Corrupted case profile mapping")

@app.get("/api/status")
def get_system_status():
    """Retrieve system diagnostics states and online models."""
    try:
        status = dict(model_manager.get_model_status())
        from models.andi_pipeline import classifier_status
        status.update(classifier_status())
        return {
            "status": "online",
            "models": status,
            "engine": "FastAPI + TensorFlow/PyTorch DirectML"
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/api/hardware")
def get_hardware_status():
    """Retrieve real-time hardware telemetry (CPU, RAM, GPU via nvidia-smi)."""
    import psutil
    import platform
    import subprocess
    
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
    except:
        cpu_percent = 0.0

    gpu_info = {
        "name": "Simulated RTX",
        "power": 0.0,
        "clock": 0.0,
        "vram_used": 0.0,
        "vram_total": 0.0,
        "temp": 0.0,
        "driver": "N/A",
        "real": False
    }
    
    try:
        # Try to use nvidia-smi to get real hardware data
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,power.draw,clocks.current.graphics,memory.used,memory.total,temperature.gpu,driver_version", "--format=csv,noheader,nounits"],
            encoding='utf-8'
        )
        if result:
            parts = [p.strip() for p in result.strip().split(',')]
            if len(parts) >= 7:
                def parse_float(val: str, scale: float = 1.0) -> float:
                    try:
                        c = val.strip()
                        if not c or any(x in c for x in ["[Not Supported]", "[N/A]", "N/A", "N/D"]):
                            return 0.0
                        return float(c) * scale
                    except:
                        return 0.0

                gpu_info["name"] = parts[0]
                gpu_info["power"] = parse_float(parts[1])
                gpu_info["clock"] = parse_float(parts[2])
                gpu_info["vram_used"] = parse_float(parts[3], 1.0 / 1024.0) # Convert MB to GB
                gpu_info["vram_total"] = parse_float(parts[4], 1.0 / 1024.0)
                gpu_info["temp"] = parse_float(parts[5])
                gpu_info["driver"] = parts[6]
                gpu_info["real"] = True
    except Exception as e:
        logger.warning(f"Could not fetch real GPU info (no nvidia-smi): {e}")
        pass
        
    return {
        "cpu": cpu_percent,
        "ram_used": psutil.virtual_memory().percent if hasattr(psutil, 'virtual_memory') else 0.0,
        "gpu": gpu_info,
        "system": platform.system()
    }

@app.get("/api/models")
def get_models_metadata():
    """Retrieve specifications and target categories of loaded networks."""
    try:
        # If model_manager has model_info, return it
        if hasattr(model_manager, 'model_info'):
            return model_manager.model_info
        return {
            'bci2a_crdae': {'name': 'BCI2A CRDAE', 'output_classes': ['Left', 'Right', 'Foot', 'Tongue']},
            'eeg_pd': {'name': 'Parkinson\'s Detector', 'output_classes': ['Healthy', 'Parkinson\'s']},
            'brain_tumor_mri': {'name': 'MRI Morphology', 'output_classes': ['Tumor', 'No Tumor']},
            'neuroformer': {'name': 'Neuroformer', 'output_classes': ['AD', 'CN', 'FTD']},
            'spectra_sz': {'name': 'SPECTRA-SZ', 'output_classes': ['Healthy', 'Schizophrenia']}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/diagnose")
async def run_diagnose(
    file: Optional[UploadFile] = File(None),
    case_id: Optional[str] = Form(None),
    referral_note: Optional[str] = Form(None),
    sampling_rate: Optional[float] = Form(None)
):
    """ANDI pipeline: telemetry -> quality gate -> A_top routing -> classifier inference -> Virtual CMO report.
    sampling_rate is used only for formats that do not store it (CSV/TXT/NPY); default 250 Hz."""
    from models.andi_pipeline import run_andi
    if file is not None:
        file_bytes = await file.read()
        data, data_type, fs, ch_names = process_file_bytes(file_bytes, file.filename)
        filename = file.filename
    elif case_id is not None:
        data, data_type, fs, ch_names = load_case_data(case_id)
        filename = CASE_FILE_MAPPING[case_id][0].split('/')[-1]
    else:
        raise HTTPException(status_code=400, detail="Must provide either file or case_id")
    fs = float(fs or sampling_rate or 250.0)
    logger.info(f"Ingested signal: {filename} ({data_type}) shape {data.shape} fs={fs}")

    try:
        out = run_andi(data, fs, ch_names, data_type, referral_note or "")
    except Exception as e:
        logger.error(f"ANDI pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    d = out["routing"]
    num = lambda v: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
    telemetry = {k: (list(v) if isinstance(v, tuple) else num(v)) for k, v in d["telemetry"].items()}
    rejected = d["phi_gate"] == 0 or d["selected_model"] == "uncertain"

    results, individual_reports = {}, {}
    names = {"nhrn_pd": "NHRN-PD", "neuroformer": "Neuroformer", "spectra_sz": "SPECTRA-SZ"}
    for key, label in names.items():
        r = out["results"].get(key)
        if r is None:
            results[key] = {"prediction": "Not run", "probability": 0.0, "model_used": label,
                            "below_threshold": True, "class_probabilities": {}}
            individual_reports[key] = f"{label}: not run (signal rejected by the telemetry gate)."
        elif not r.get("applicable"):
            results[key] = {"prediction": "Not applicable", "probability": 0.0, "model_used": label,
                            "below_threshold": True, "class_probabilities": {}, "reason": r.get("reason")}
            individual_reports[key] = f"{label}: not run ({r.get('reason')})."
        else:
            results[key] = {"prediction": r["prediction"], "probability": float(r["probability"]), "model_used": label,
                            "below_threshold": False,
                            "class_probabilities": {k: float(v) for k, v in r["class_probabilities"].items()},
                            "routed": d["selected_model"] == key}
            probs = ", ".join(f"{k} {v:.1%}" for k, v in r["class_probabilities"].items())
            routed = " Routed endpoint." if d["selected_model"] == key else ""
            if r.get("channel_order_assumed"):
                routed += " Electrode labels missing: standard 10-20 channel order assumed."
            individual_reports[key] = (f"{label}: {r['prediction']} ({float(r['probability']):.1%}; {probs}; "
                                       f"{r['n_windows']} windows).{routed}")
    hc = d["selected_model"] == "healthy_control"
    results["healthy_control"] = {"prediction": "Routed (no disease-specific classifier)" if hc else "Inactive",
                                  "probability": float(d["tau_route"]) if hc else 0.0, "model_used": "Healthy baseline route",
                                  "below_threshold": not hc, "class_probabilities": {}}
    individual_reports["healthy_control"] = ("Referral indicates a baseline / control assessment." if hc
                                             else "Not the routed endpoint.")
    results["uncertain"] = {"prediction": "Uncertain (Rejected)" if rejected else "Passed",
                            "probability": 1.0 if rejected else 0.0, "model_used": "Telemetry gate Phi(t)",
                            "below_threshold": not rejected, "class_probabilities": {}}
    individual_reports["uncertain"] = d["reasoning"] if rejected else (
        f"Signal passed the telemetry gate (sigma={telemetry['sigma']:.2f} uV, H_spec={telemetry['h_spec']:.3f}).")

    dc = d.get("data_characteristics", {})
    return {
        "filename": filename,
        "data_type": data_type,
        "characteristics": {"shape": list(dc.get("shape", data.shape)), "channels": int(dc.get("channels", 1)),
                            "samples": int(dc.get("samples", 0)), "duration_estimate": float(dc.get("duration_estimate", 0.0)),
                            "sampling_rate": fs, "signal_quality": str(dc.get("signal_quality", "medium"))},
        "routing": {
            "selected_model": str(d["selected_model"]),
            "confidence": float(d.get("confidence", 0.0)),
            "reasoning": str(d.get("reasoning", "")),
            "all_scores": {k: float(v) for k, v in d.get("all_scores", {}).items()},
            "phi_gate": int(d["phi_gate"]),
            "gamma_guard": int(d["gamma_guard"]),
            "alpha_ambig": float(d["alpha_ambig"]) if d.get("alpha_ambig") is not None else None,
            "lambda_rag": float(d.get("lambda_rag", 0.5)),
            "telemetry": telemetry
        },
        "results": results,
        "individual_reports": individual_reports,
        "cmo": {k: ({kk: num(vv) for kk, vv in v.items()} if isinstance(v, dict) else num(v)) for k, v in out["cmo"].items()},
        "five_class": {k: ({kk: num(vv) for kk, vv in v.items()} if isinstance(v, dict) else (num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v))
                       for k, v in out["five_class"].items()},
        "guidelines": [{"guideline_id": g["guideline_id"], "source": g["source"], "similarity": float(g["similarity"])}
                       for g in out["guidelines"]],
        "synthesis": out["report"]
    }


# Single-container demo: serve the statically exported dashboard (frontend/out) from the same server as the API
_DASHBOARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "out")
if os.path.isdir(_DASHBOARD):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_DASHBOARD, html=True), name="dashboard")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
