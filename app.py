import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time

# Set page config
st.set_page_config(
    page_title="Agentic Disease Finder",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Imports for logic
try:
    from models.model_manager import ModelManager  # TensorFlow models (BCI / MRI); not needed by the ANDI EEG pipeline
except Exception:
    ModelManager = None
from models.agentic_decision import AgenticDecisionSystem
from utils.preprocessing import EEGPreprocessor
# from utils.visualization import VisualizationHelper # Assuming this exists or we mock it if needed

# --- Header & Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    /* Let Streamlit's config.toml handle global backgrounds and text colors */
    
    .glass-panel {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .glass-panel:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    }
    
    .gradient-text {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    /* Premium Button overrides */
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        background-size: 200% auto;
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.5rem;
        transition: 0.5s;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        width: 100%;
        height: 3.5em;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .stButton>button:hover {
        background-position: right center;
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.6);
        color: white;
    }
    /* Elegant Sidebar & Navigation Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.05) !important;
    }
    
    /* Hide the default radio button circles */
    div[role="radiogroup"] > label > div:first-of-type {
        display: none !important;
    }
    
    /* Style the radio labels as modern sidebar buttons */
    div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.03);
        padding: 12px 15px !important;
        border-radius: 12px !important;
        margin-bottom: 8px;
        transition: all 0.3s ease;
        border: 1px solid rgba(255, 255, 255, 0.05);
        cursor: pointer;
        width: 100%;
    }
    
    div[role="radiogroup"] > label:hover {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        transform: translateX(4px);
    }
    
    /* Highlight the actively selected sidebar tab */
    div[role="radiogroup"] > label[data-baseweb="radio"] input:checked + div {
        background: transparent !important;
    }
    
    div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.2), rgba(129, 140, 248, 0.2)) !important;
        border-left: 4px solid #38bdf8 !important;
        border-radius: 8px !important;
    }
    
    div[role="radiogroup"] p {
        font-weight: 600 !important;
        font-size: 1.05rem !important;
        margin: 0 !important;
    }
    
    /* Custom metric card */
    .metric-card {
        background: rgba(0, 0, 0, 0.2);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        border-left: 4px solid #818cf8;
        height: 100%;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 8px;
    }
    
    /* Probability Bars */
    .prob-container {
        margin-top: 12px;
    }
    .prob-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
        color: #cbd5e1;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .prob-bar-bg {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 6px;
        height: 14px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .prob-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        border-radius: 6px;
        transition: width 1.5s cubic-bezier(0.4, 0, 0.2, 1);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align: center; margin-bottom: 2rem; padding-top: 1rem;">
    <h1 class='gradient-text' style='font-size: 3.5rem; margin-bottom: 0.5rem;'>🧠 Agentic Disease Finder</h1>
    <h3 style='color: #94a3b8; font-weight: 400; margin-top: 0; letter-spacing: 1px;'>Agent-Driven Multi-Modal Diagnostic Suite</h3>
</div>
<div class="glass-panel" style="margin-bottom: 2.5rem; padding: 24px; border-left: 4px solid #38bdf8; background: rgba(56, 189, 248, 0.05);">
    <p style="color: #f8fafc; font-size: 1.1rem; line-height: 1.7; margin: 0; font-weight: 300;">
        Welcome to the next generation of clinical analysis. This system utilizes an <strong>Agentic Architecture</strong> that functions as a virtual Chief Medical Officer. Rather than relying on a single diagnostic algorithm, the agent concurrently processes your raw clinical data across multiple specialized neural networks—ranging from Deep Sequence temporal modeling to Spatial Morphology CNNs—to synthesize a comprehensive, holistic medical report.
    </p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.image("https://img.icons8.com/color/96/000000/brain--v1.png", width=80)
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Go to:", ["🩺 Clinical Diagnosis", "🧪 Sample Data Analysis", "📈 Model Performance", "ℹ️ System Info"])

# --- Helper Functions ---
@st.cache_resource
def load_system():
    model_manager = ModelManager() if ModelManager is not None else None
    agentic_system = AgenticDecisionSystem()
    preprocessor = EEGPreprocessor()
    return model_manager, agentic_system, preprocessor

try:
    model_manager, agentic_system, preprocessor = load_system()
except Exception as e:
    st.error(f"Failed to load system components: {e}")
    st.stop()

def process_uploaded_file(uploaded_file):
    """Returns (data in microvolts as (samples, channels), file type, sampling rate or None, channel names or None)."""
    name = uploaded_file.name.lower()

    if name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
        fs = None
        if 'Time' in df.columns:
            dt = float(np.median(np.diff(df['Time'].values[:1000].astype(float)))) if len(df) > 2 else 0.0
            fs = round(1.0 / dt, 3) if dt > 0 else None
            df = df.drop(columns=['Time'])
        return df.values, 'csv', fs, [str(c) for c in df.columns]

    elif name.endswith('.txt'):
        try:
            data = np.loadtxt(uploaded_file)
            return data, 'txt', None, None
        except Exception:
            return None, None, None, None

    elif name.endswith('.npy'):
        try:
            data = np.load(uploaded_file)
            return data, 'npy', None, None
        except Exception:
            return None, None, None, None

    elif name.endswith(('.edf', '.bdf')):
        try:
            import mne
            import tempfile
            import os
            # MNE requires a file path
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(name)[1]) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            raw = mne.io.read_raw(tmp_path, preload=True, verbose=False)
            raw.pick("eeg")  # drop markers / status channels
            data = raw.get_data().T * 1e6  # volts -> microvolts; (channels, time) -> (time, channels)
            fs, ch_names = float(raw.info["sfreq"]), list(raw.ch_names)

            os.unlink(tmp_path)
            return data, ('edf' if name.endswith('.edf') else 'bdf'), fs, ch_names
        except Exception as e:
            st.error(f"Error parsing EDF/BDF: {e}")
            return None, None, None, None

    return None, None, None, None

def run_agentic_analysis(data, file_name, fs, ch_names, referral_note):
    """ANDI pipeline: telemetry -> quality gate -> A_top routing -> classifier inference -> Virtual CMO report."""
    from models.andi_pipeline import run_andi
    with st.spinner("Agent is running multi-model clinical analysis..."):
        file_ext = os.path.splitext(file_name)[1].lstrip('.').lower() if file_name else 'csv'
        out = run_andi(data, fs, ch_names, file_ext, referral_note or "")
        decision = out["routing"]
        selected_model = decision["selected_model"]
        tel = decision["telemetry"]

        st.markdown(f"""
        <div class="glass-panel" style="border-left: 4px solid #10b981; background: rgba(16, 185, 129, 0.08); margin-bottom: 24px;">
            <div style="color: #10b981; font-size: 0.85rem; text-transform: uppercase; font-weight: 800; letter-spacing: 1px; margin-bottom: 4px;">
                🧠 MASTER ORCHESTRATION AGENT ROUTING POLICY CORE (A_top)
            </div>
            <div style="font-size: 1.4rem; font-weight: bold; color: #f8fafc; margin-bottom: 4px;">
                Model Endpoint Selected: <span style="color: #34d399;">{selected_model.upper()}</span>
            </div>
            <div style="color: #a7f3d0; font-size: 1.05rem; font-weight: 600; margin-bottom: 10px;">
                τ_route = {decision['tau_route']:.2f} &nbsp;|&nbsp; Φ(t) = {decision['phi_gate']} &nbsp;|&nbsp; α_ambig = {decision.get('alpha_ambig', 0):.2f} &nbsp;|&nbsp; γ_guard = {decision['gamma_guard']}
            </div>
            <div style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.5;">
                <b>Telemetry:</b> fs = {fs:g} Hz, duration = {tel['duration']:.1f} s, σ = {tel['sigma']:.2f} µV, H_spec = {tel['h_spec']:.3f}, channels = {tel['c_active']}<br>
                <b>Agent reasoning:</b> {decision['reasoning']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        names = {"nhrn_pd": "NHRN-PD", "neuroformer": "Neuroformer", "spectra_sz": "SPECTRA-SZ"}
        st.markdown("<h3 class='gradient-text' style='margin-top: 20px;'>Specialist Classifier Outputs</h3>", unsafe_allow_html=True)
        cols = st.columns(len(names))
        for idx, (model_key, model_name) in enumerate(names.items()):
            res = out["results"].get(model_key)
            with cols[idx]:
                if res is None or not res.get("applicable"):
                    why = "signal rejected by the telemetry gate" if res is None else res.get("reason")
                    st.markdown(f"""
                    <div class="glass-panel" style="padding: 16px; margin-bottom: 16px; border-top: 4px solid #475569; min-height: 250px;">
                        <div style="color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; margin-bottom: 8px;">{model_name}</div>
                        <div style="font-size: 1.2rem; font-weight: bold; color: #94a3b8;">Not run</div>
                        <div style="color: #94a3b8; font-size: 0.9rem;">{why}</div>
                    </div>""", unsafe_allow_html=True)
                    continue
                routed = " (routed)" if model_key == selected_model else ""
                prob_html = "<div class='prob-container'>"
                for cls, p_val in res['class_probabilities'].items():
                    prob_html += f"<div style='margin-bottom: 8px;'><div class='prob-label' style='font-size: 0.75rem; margin-bottom: 2px;'><span>{cls}</span><span>{p_val:.1%}</span></div><div class='prob-bar-bg' style='height: 6px;'><div class='prob-bar-fill' style='width: {p_val*100}%;'></div></div></div>"
                prob_html += "</div>"
                note = "<div style='color:#fbbf24;font-size:0.8rem;'>Electrode labels missing: standard 10-20 order assumed.</div>" if res.get("channel_order_assumed") else ""
                st.markdown(f"""
                <div class="glass-panel" style="padding: 16px; margin-bottom: 16px; border-top: 4px solid #818cf8; min-height: 250px;">
                    <div style="color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; margin-bottom: 8px;">{model_name}{routed}</div>
                    <div style="font-size: 1.5rem; font-weight: bold; color: #f8fafc; margin-bottom: 4px;">{res['prediction']}</div>
                    <div style="color: #38bdf8; font-size: 1rem; font-weight: 600;">{res['probability']:.2%} &nbsp;·&nbsp; {res['n_windows']} windows</div>
                    <div style='height: 10px;'></div>{prob_html}{note}
                </div>""", unsafe_allow_html=True)

        st.markdown("<h3 class='gradient-text'>🧠 Virtual CMO Synthesized Clinical Report</h3>", unsafe_allow_html=True)
        cmo = out["cmo"]
        report_html = out["report"].replace("\n", "<br>")
        st.markdown(f"""
        <div class="glass-panel" style="border-left: 4px solid #c084fc; background: rgba(139, 92, 246, 0.05);">
            <div style="color: #e2e8f0; font-size: 1.05rem; line-height: 1.6;">
                {report_html}<br><br>
                <span style="color:#94a3b8;">δ_conflict = {cmo.get('delta_conflict')} · γ_guard = {cmo.get('gamma_guard')}</span><br>
                <i style='color: #94a3b8;'>Research prototype output; not a medical diagnosis.</i>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if out["guidelines"]:
            with st.expander("Retrieved guideline passages"):
                for g in out["guidelines"]:
                    st.markdown(f"**{g['source']}** (similarity {g['similarity']:.3f})  \n{g['text']}")


# --- Main App Logic ---

if app_mode == "🩺 Clinical Diagnosis":
    st.markdown("---")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("1. Upload Clinical Data")
        uploaded_file = st.file_uploader("Upload Signal Data (CSV, TXT, NPY, EDF, BDF)", type=['csv', 'txt', 'npy', 'edf', 'bdf'])
        
        referral_note = st.text_area("Physician referral note", placeholder="e.g. Query Parkinson's disease: resting tremor and bradykinesia.")
        data = None
        data_type = None
        file_name = None
        fs, ch_names = None, None
        
        if uploaded_file:
            data, data_type, fs, ch_names = process_uploaded_file(uploaded_file)
            if data is not None:
                st.success(f"Loaded {data_type.upper()} File: {uploaded_file.name}")
                file_name = uploaded_file.name
                if fs is None:
                    fs = st.number_input("Sampling rate (Hz) - not stored in this file format", min_value=1.0, value=250.0)
            
    with col2:
        st.subheader("2. Data Visualization")
        if data is not None:
            if data_type == 'csv':
                st.line_chart(data[:, :3]) # Show first 3 channels
                st.caption("Displaying first 3 channels")
        else:
            st.info("Upload data to see visualization.")

    # Analysis Section
    if data is not None:
        st.markdown("---")
        st.subheader("3. Agentic Analysis")
        
        if st.button("Start Diagnosis"):
            run_agentic_analysis(data, file_name, fs, ch_names, referral_note)

elif app_mode == "🧪 Sample Data Analysis":
    st.markdown("---")
    st.subheader("Simulate Clinical Diagnosis with Sample Data")
    st.write("Select one of the pre-generated synthetic datasets below to test the multi-modal pipeline without needing to upload your own files.")
    
    import os
    sample_files = []
    if os.path.exists("sample_data"):
        sample_files = [f for f in os.listdir("sample_data") if f.endswith(('.csv', '.npy'))]
        
    if not sample_files:
        st.warning("No sample data found! Please run `generate_test_data.py` first.")
    else:
        selected_file = st.selectbox("Select Sample Dataset:", sample_files)
        
        data = None
        data_type = None
        if selected_file:
            file_path = os.path.join("sample_data", selected_file)
            fs, ch_names = 250.0, None
            if selected_file.endswith('.csv'):
                df = pd.read_csv(file_path)
                if 'Time' in df.columns:
                    dt = float(np.median(np.diff(df['Time'].values[:1000].astype(float))))
                    fs = round(1.0 / dt, 3) if dt > 0 else 250.0
                    df = df.drop(columns=['Time'])
                ch_names = [str(c) for c in df.columns]
                data = df.values
                data_type = 'csv'
            elif selected_file.endswith('.npy'):
                data = np.load(file_path)
                data_type = 'npy'
                
            st.success(f"Loaded {selected_file}")
            
            st.markdown("---")
            sample_referral = st.text_area("Physician referral note", key="sample_referral")
            if st.button("Run Multi-Modal Analysis on Sample"):
                run_agentic_analysis(data, selected_file, fs, ch_names, sample_referral)

elif app_mode == "📈 Model Performance":
    st.header("Agentic Model Performance & Benchmarks")
    
    st.markdown("### 🏛️ System Architecture & Orchestration Flow")
    if os.path.exists("springer_paper/top_agent_block_diagram.png"):
        st.image("springer_paper/top_agent_block_diagram.png", caption="Master Orchestration Agent Policy Architecture & Dynamic Pipeline", use_column_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Multi-Domain Confusion Matrices & Evaluation Metrics")
    
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Unified 3-Domain Confusion Matrix**")
        if os.path.exists("springer_paper/unified_confusion_matrix.png"):
            st.image("springer_paper/unified_confusion_matrix.png", use_column_width=True)
        elif os.path.exists("outputs/bci2a_confusion_matrix_enhanced.png"):
            st.image("outputs/bci2a_confusion_matrix_enhanced.png", use_column_width=True)
            
    with cols[1]:
        st.markdown("**Master Agent Score Analysis**")
        if os.path.exists("springer_paper/top_agent_score_analysis.png"):
            st.image("springer_paper/top_agent_score_analysis.png", use_column_width=True)
        elif os.path.exists("outputs/eeg_pd_confusion_matrix_enhanced.png"):
            st.image("outputs/eeg_pd_confusion_matrix_enhanced.png", use_column_width=True)
            
    cols2 = st.columns(2)
    with cols2[0]:
        st.markdown("**Classification Performance Across Disorders**")
        if os.path.exists("springer_paper/performance_comparison.png"):
            st.image("springer_paper/performance_comparison.png", use_column_width=True)
            
    with cols2[1]:
        st.markdown("**Transaction Execution Latency Comparison**")
        if os.path.exists("springer_paper/latency_comparison.png"):
            st.image("springer_paper/latency_comparison.png", use_column_width=True)
            
    st.markdown("---")
    st.markdown("### 📝 Clinical Research Evaluation Summary")
    if os.path.exists("outputs/PAPER_ANALYSIS_SECTION.md"):
        with open("outputs/PAPER_ANALYSIS_SECTION.md", "r") as f:
            analysis_text = f.read()
            st.markdown(analysis_text)
    elif os.path.exists("AGENTIC_SYSTEM_EVALUATION_REPORT.md"):
        with open("AGENTIC_SYSTEM_EVALUATION_REPORT.md", "r") as f:
            st.markdown(f.read())

elif app_mode == "ℹ️ System Info":
    st.markdown("<h2 class='gradient-text'>System Architecture</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="glass-panel" style="margin-bottom: 20px; border-left: 4px solid #38bdf8;">
        <h4 style="color: #f8fafc; margin-top: 0;">Multi-Modal Agentic Framework</h4>
        <p style="color: #cbd5e1; line-height: 1.6;">
            The <b>Agentic Disease Finder</b> represents a paradigm shift from traditional single-model classifiers. 
            Instead of forcing the user to manually select the correct model for their data, the system utilizes an overarching 
            <b>Virtual Chief Medical Officer (CMO)</b> agent. When raw data (in any format: EDF, BDF, NPY, CSV, TXT) is ingested, 
            the Agent concurrently normalizes the signal into both 1D temporal sequences and 2D spatial matrices, routing it through all available specialized neural networks simultaneously.
        </p>
    </div>
    
    <div class="glass-panel" style="margin-bottom: 20px; border-left: 4px solid #818cf8;">
        <h4 style="color: #f8fafc; margin-top: 0;">Active Clinical Neural Networks</h4>
        <ul style="color: #cbd5e1; line-height: 1.8;">
            <li>🧠 <b>Neuroformer (Alzheimer's/FTD):</b> A deep temporal sequence transformer designed to identify subtle cognitive decline signatures over long-range EEG epochs.</li>
            <li>🌊 <b>Parkinson's Detector (EEG-PD):</b> An oscillatory frequency analyzer screening resting-state signals for classic Parkinsonian theta/beta anomalies.</li>
            <li>⚡ <b>Motor Function (BCI2A):</b> A spatial-temporal mapping network for decoding cortical motor imagery intents (Left/Right Hand, Foot, Tongue).</li>
            <li>🖼️ <b>Structural Morphology (Brain MRI):</b> An open-source <i>MobileNetV2</i> transfer-learning CNN that analyzes spatial matrices to identify intracranial tumors (Glioma, Meningioma, Pituitary).</li>
            <li>🧬 <b>SPECTRA (Schizophrenia):</b> A multi-scale cognitive task routing architecture that detects complex psychiatric signatures in frequency and spatial domains.</li>
            <li>🌀 <b>NHRN (Parkinson's Disease):</b> A Neuromorphic Hierarchical Resonance Network that evaluates complex cortical resonance patterns across 10 specialized neural levels.</li>
        </ul>
    </div>
    
    <div class="glass-panel" style="border-left: 4px solid #c084fc;">
        <h4 style="color: #f8fafc; margin-top: 0;">Technology Stack</h4>
        <p style="color: #cbd5e1; line-height: 1.6; margin-bottom: 0;">
            <b>Core UI/UX:</b> Streamlit, Custom Glassmorphism CSS<br>
            <b>Data Ingestion:</b> MNE-Python (EDF/BDF), NumPy, Pandas<br>
            <b>Deep Learning Backends:</b> TensorFlow 2.x, Keras (MobileNetV2), PyTorch<br>
            <b>Inference Mode:</b> CPU (TensorFlow-DirectML / WSL2 compatible for GPU Acceleration)
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h3 style='color: #f8fafc; margin-top: 30px; margin-bottom: 15px;'>Live Model Status Monitor</h3>", unsafe_allow_html=True)
    from models.andi_pipeline import classifier_status
    status = dict(model_manager.get_model_status()) if model_manager is not None else {}
    status.update(classifier_status())

    cols = st.columns(4)
    for idx, (model_name, is_ready) in enumerate(status.items()):
        color = "#10b981" if is_ready else "#ef4444"
        icon = "✅ ONLINE" if is_ready else "❌ OFFLINE"
        with cols[idx % 4]:
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.03); padding: 15px; border-radius: 12px; text-align: center; border-bottom: 3px solid {color}; border-top: 1px solid rgba(255,255,255,0.05);">
                <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; font-weight: 600; margin-bottom: 8px;">{model_name}</div>
                <div style="color: {color}; font-weight: 800; letter-spacing: 1px;">{icon}</div>
            </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("Agentic Disease Finder v1.0 | Research Prototype")
