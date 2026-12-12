# UAV-HybridNet: Explainable Hybrid Deep Learning for UAV Network Intrusion Detection

Code for the paper on UAV-HybridNet (under review). UAV-HybridNet encodes every feature with piecewise-linear encoding
(PLE) and a per-feature token, then applies a multi-scale residual CNN with squeeze-and-excitation, a bidirectional GRU,
multi-head self-attention, attention + max pooling, a wide branch and a sigmoid gate. UAV-HybridNet-F fuses its class
probabilities with a gradient-boosted tree model, with the fusion weight chosen on the validation set.

## Contents

| File | Purpose |
|---|---|
| `uav_hybridnet.py` | data audit and loading, preprocessing, all models, training, metrics, statistics, reports, explainability |
| `uav_hybridnet.ipynb` | runs the main experiment, the extras and the explainability analysis |
| `requirements.txt` | Python packages |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended for the full protocol.

## Data

| Dataset | Source |
|---|---|
| UAV-NIDD | H. J. Hadi et al., *IEEE Trans. Netw. Sci. Eng.*, 2025, doi: 10.1109/TNSE.2025.3553442 |
| UAVIDS-2025 | Q. Zeng, A. Bashir and F. Nait-Abdesselam, *IEEE CNS*, 2025, doi: 10.1109/CNS66487.2025.11194990 |
| ISOT Drone Anomaly Detection Dataset | ISOT Research Lab, University of Victoria: https://onlineacademiccommunity.uvic.ca/isot/2024/12/05/drone-datasets/ |
| UNSW-NB15 | N. Moustafa and J. Slay, *MilCIS*, 2015, doi: 10.1109/MilCIS.2015.7348942 |

The datasets are not redistributed here; download them from their sources.

Expected layout:

```
data/
├── UAV-NIDDS/                                  # UAV-NIDD: Case 1 (UAV), Case 2 (access point), Case 3 (GCS) CSV files
├── UAVIDS-2025/                                # UAVIDS-2025 CSV file
├── UAV-XAI-Forensics Drone Master Dataset/     # ISOT drone dataset (DJI Tello)
└── UNSW-NB15/                                  # UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv
```

Folder names are matched case-insensitively and files are found recursively. If a file is not found automatically,
give its path in the `paths` setting, e.g. `paths={"UAVIDS-2025": "/path/to/file.csv"}`. Set the data folder either by
editing `DEFAULT_ROOT` in the notebook or with the environment variable `UAV_DATA_ROOT`.

The same leakage audit is applied before every experiment (removed columns, de-duplication before splitting, merging of
indistinguishable classes); see the companion repository `uav-ids-leakage-audit` for the audit study itself.

## Protocol (as in the paper)

* 70/10/20 stratified split, data seed 2024, at most 100,000 records per class; official split for UNSW-NB15
* signed log1p, z-score with training statistics, clip to ±8; one-hot for ≤32 categories, frequency encoding otherwise
* AdamW (2×10^-3), one-cycle schedule, batch 512, up to 40 epochs, early stopping (patience 7), mixed precision
* focal loss (γ = 2) with class weights ∝ n^-1/2 for UAV-HybridNet v2/v3
* seeds 42, 43, 44; primary metric: macro-F1

## Outputs (`results_scopus/`)

Per run: `results.csv`, confusion matrices, ROC curves, training history. Summary: mean ± std tables, ranks,
significance tests, LaTeX tables and figures. Explainability: `results_scopus/xai/` (global and per-class importance,
deletion curves and AUC, agreement between methods, SHAP on raw versus audited data).

## Citation

Please cite the paper if you use this code (reference will be added on publication).
