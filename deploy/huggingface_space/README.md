---
title: ANDI EEG Decision Support Demo
emoji: 🧠
colorFrom: purple
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# ANDI: Agentic Neurological Disorder Identifier (demo)

Research prototype for EEG decision support: quality gate, routing to the NHRN-PD, Neuroformer, and SPECTRA-SZ specialists,
and a five-class decision (HC, PD, AD, SZ, Uncertain) for clinician review. Open the **Virtual CMO** page, choose one of the
five example recordings (real excerpts from public EEG cohorts) or upload an EDF/BDF/CSV file, and run diagnostics.

The example participants belong to cohorts used to train the shipped arbiter, so the outputs on them illustrate the
application; held-out performance is reported in the accompanying manuscript. ANDI is not a medical device and its output
is not a diagnosis. Do not upload identifiable patient data.

Code, data sources, and reproduction scripts: https://github.com/rajveer111-maker/Disese_finder_agentic

## Deploying this Space (for the authors)
1. Create a new Space on huggingface.co with SDK **Docker** (CPU basic is enough).
2. Clone the Space, copy the contents of the GitHub repository into it, and copy `deploy/huggingface_space/Dockerfile`
   and `deploy/huggingface_space/README.md` to the Space root (replacing the repository's own Dockerfile and README there).
3. Commit and push to the Space; the build takes several minutes. The demo then runs at `https://huggingface.co/spaces/<user>/<space>`.
