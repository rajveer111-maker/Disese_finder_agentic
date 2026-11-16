"""Write the five example uploads shown in the ANDI dashboard: real 60-s excerpts (10-70 s, as in the paper's evaluation)
from public cohorts, saved as EDF. The first participant by ID in each group is used (no selection by result).
Note: these participants were part of the cohorts used to train the shipped arbiter, so the dashboard output on them
illustrates the application; held-out performance is reported in the paper.
Sources (public): ds004504 (CC0), ds002778 (CC0), ASZED-153 (Zenodo 10.5281/zenodo.14178398, CC BY 4.0).
Run from the repository root: python example_cases/make_example_cases.py"""
import os, glob
import numpy as np, pandas as pd, mne, pyedflib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SD = os.path.join(ROOT, "sample_data")
OUT = os.path.dirname(os.path.abspath(__file__))


def excerpt(raw, start=10.0, dur=60.0):
    raw.pick("eeg"); fs = raw.info["sfreq"]; x = raw.get_data() * 1e6
    a = int(start * fs) if x.shape[1] >= int((start + dur) * fs) else 0
    return x[:, a: a + int(dur * fs)], fs, raw.ch_names


def write(name, x, fs, ch):
    hdr = []
    for c, s in zip(ch, x):
        lo, hi = float(np.floor(s.min())) - 1, float(np.ceil(s.max())) + 1
        hdr.append({"label": c[:16], "dimension": "uV", "sample_frequency": fs, "physical_min": lo, "physical_max": hi,
                    "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""})
    path = os.path.join(OUT, name)
    pyedflib.highlevel.write_edf(path, x, hdr)
    print(f"{name}: {x.shape[0]} ch, {fs:g} Hz, {x.shape[1] / fs:.0f} s")


ad = pd.read_csv(os.path.join(SD, "AD_data", "participants.tsv"), sep="\t")
ad_id = ad[ad.Group == "A"].participant_id.iloc[0]; cn_id = ad[ad.Group == "C"].participant_id.iloc[0]
x, fs, ch = excerpt(mne.io.read_raw(glob.glob(os.path.join(SD, "AD_data", ad_id, "eeg", "*.set"))[0], preload=True))
write(f"AD_ds004504_{ad_id}_eyesclosed_60s.edf", x, fs, ch)
x, fs, ch = excerpt(mne.io.read_raw(glob.glob(os.path.join(SD, "AD_data", cn_id, "eeg", "*.set"))[0], preload=True))
write(f"HC_ds004504_{cn_id}_eyesclosed_60s.edf", x, fs, ch)
# corrupted copy of the healthy excerpt: 50 Hz mains noise at 5x the EEG s.d. (rejected by the quality gate)
t = np.arange(x.shape[1]) / fs
write(f"Corrupted_50Hz_ds004504_{cn_id}_60s.edf", x + 5 * x.std() * np.sin(2 * np.pi * 50 * t), fs, ch)
pd_file = sorted(glob.glob(os.path.join(SD, "PD_data", "PD_DATA", "PD", "*ses-off*.bdf")))[0]
raw = mne.io.read_raw_bdf(pd_file, preload=True); raw.pick([c for c in raw.ch_names if c != "Status"])
x, fs, ch = excerpt(raw)
write(f"PD_ds002778_{os.path.basename(pd_file).split('_')[0]}_medOFF_60s.edf", x, fs, ch)
sz_file = os.path.join(SD, "SZ_data", "ASZED_extracted", "ASZED-153", "ASZED", "version_1.1", "node_1", "subset_1", "subject_10", "1", "Phase 2.edf")
x, fs, ch = excerpt(mne.io.read_raw_edf(sz_file, preload=True))
write(f"SZ_ASZED_subject_10_phase2_{x.shape[1] / fs:.0f}s.edf", x, fs, ch)
