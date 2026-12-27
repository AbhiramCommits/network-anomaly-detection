# Network Anomaly Detection

Unsupervised anomaly detection on network flow data using **Isolation Forest** and a
**PyTorch AutoEncoder**. Evaluated on real traffic from the
[CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) benchmark, and on a synthetic sample with the same columns.

## Results on real traffic (CICIDS2017)

Both models learn from Monday, which has normal traffic only, and are tested on Wednesday, the day of the DoS attacks: 584,991 flows, of
which 193,756 are attacks. The alarm threshold is the 95th percentile of the training scores, so no attack labels are used.

| Attack | Flows | Isolation Forest precision | Isolation Forest recall | AutoEncoder precision | AutoEncoder recall |
|---|---:|---:|---:|---:|---:|
| **All attacks** | 193,756 | 0.866 | 0.781 | **0.880** | **0.895** |
| DoS Hulk | 172,846 | 0.859 | 0.824 | 0.868 | 0.901 |
| DoS GoldenEye | 10,286 | 0.057 | 0.136 | 0.279 | 0.890 |
| DoS slowloris | 5,385 | 0.118 | 0.582 | 0.126 | 0.635 |
| DoS Slowhttptest | 5,228 | 0.158 | 0.840 | 0.175 | 0.957 |
| Heartbleed | 11 | 0.001 | 1.000 | 0.001 | 1.000 |

ROC AUC over all attacks is 0.929 for the Isolation Forest and 0.952 for the AutoEncoder.

- **Precision per attack** counts that attack's detected flows against all false alarms of the day. It is low for rare attacks because both
  models raise a false alarm on 6.0% of normal flows, about 23,500 flows. That is too many for an analyst to read one by one.
- **The overall precision is flattering.** A third of the flows that day are attacks. On a normal day most alarms would be false.
- **Only one attack day was tested**, and it has only DoS attacks and Heartbleed.
- Exact duplicate flows and rows with missing or infinite values are removed, and the destination port is not used.

Full numbers: [`outputs/cicids2017_metrics.json`](outputs/cicids2017_metrics.json). To repeat it (downloads 400 MB from a
[Hugging Face copy](https://huggingface.co/datasets/c01dsnap/CIC-IDS2017) of the dataset):

```bash
python evaluate_cicids2017.py
```

## Architecture

```mermaid
graph LR
    A[CSV] --> B[load_data]
    B --> C[drop_low_variance]
    C --> D[drop_correlated]
    D --> E[encode_labels]
    E --> F[split_data]
    F --> G[scale_features]

    G -->|train| H[IsolationForest]
    G -->|benign only| I[AutoEncoder]

    H --> J[predict_anomalies]
    I --> K[reconstruction_error]

    J --> L[evaluate]
    K --> L

    L --> M[metrics.json]
    J --> N[UMAP viz]
    K --> N
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
bash run_pipeline.sh
```

## Project Structure

```
.
├── main.py                  # CLI entry point
├── evaluate_cicids2017.py   # Evaluation on real CICIDS2017 traffic
├── run_pipeline.sh          # One-command pipeline runner
├── requirements.txt
├── mitre_mapping.md         # Feature → MITRE ATT&CK mapping
├── data/
│   ├── download_data.py     # Dataset loader + synthetic generator
│   └── cicids_sample.csv    # Generated: 50,000 flows × 84 features + label
├── src/
│   ├── preprocess.py        # Loading, cleaning, scaling, splitting
│   ├── isolation_forest.py  # IF training, prediction, evaluation
│   ├── autoencoder.py       # PyTorch AE: train, reconstruct, threshold
│   └── visualize.py         # UMAP 2-D projection plots
├── notebooks/
│   ├── 01_EDA.ipynb         # Exploratory data analysis
│   ├── 02_Preprocessing_Validation.ipynb
│   ├── 03_IsolationForest.ipynb
│   └── 04_Autoencoder.ipynb
├── outputs/
│   ├── metrics.json
│   ├── isolation_forest.pkl
│   ├── autoencoder.pth
│   └── figures/             # All plots
└── mitre_mapping.md
```

## CLI Usage

```bash
# Both models (default)
python main.py --model both --data data/cicids_sample.csv --output outputs/metrics.json

# Single model
python main.py --model isolation_forest
python main.py --model autoencoder --data data/cicids_sample.csv
```

| Flag | Choices | Default | Description |
|------|---------|---------|-------------|
| `--model` | `isolation_forest`, `autoencoder`, `both` | `both` | Model(s) to train and evaluate |
| `--data` | any `.csv` | `data/cicids_sample.csv` | Input dataset |
| `--output` | any `.json` | `outputs/metrics.json` | Metrics output path |

## Results on the synthetic sample

| Metric | Isolation Forest | AutoEncoder |
|--------|:---------------:|:-----------:|
| Precision | 0.4437 | **0.9688** |
| Recall | **0.4434** | 0.1420 |
| F1 Score | **0.4436** | 0.2477 |
| ROC-AUC | 0.6406 | **0.9803** |

On this sample the AutoEncoder ranks flows well, but its threshold lets most attacks through (recall 0.14). The threshold comes from
training data that contains attacks. In the real-traffic test above the training day has none, and recall is much higher.

## Figures (synthetic sample)

### EDA
| Class Imbalance | Correlation Heatmap | Feature Distributions |
|:---:|:---:|:---:|
| ![class_imbalance](outputs/figures/eda_class_imbalance.png) | ![correlation](outputs/figures/eda_correlation_heatmap.png) | ![distributions](outputs/figures/eda_feature_distributions.png) |

### Isolation Forest
| Score Distribution | Confusion Matrix |
|:---:|:---:|
| ![if_score](outputs/figures/if_score_distribution.png) | ![if_cm](outputs/figures/if_confusion_matrix.png) |

### AutoEncoder
| Loss Curve | Error Distribution | Confusion Matrix |
|:---:|:---:|:---:|
| ![ae_loss](outputs/figures/ae_loss_curve.png) | ![ae_error](outputs/figures/ae_error_distribution.png) | ![ae_cm](outputs/figures/ae_confusion_matrix.png) |

### UMAP Projections
| Isolation Forest | AutoEncoder |
|:---:|:---:|
| ![umap_if](outputs/figures/umap_if.png) | ![umap_ae](outputs/figures/umap_autoencoder.png) |

### Model Comparison
![comparison](outputs/figures/ae_metrics_comparison.png)

## Feature → MITRE ATT&CK

See [mitre_mapping.md](mitre_mapping.md) for a table mapping the top 15 engineered
features to [MITRE ATT&CK](https://attack.mitre.org/) technique IDs.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 01 | `01_EDA.ipynb` | Shape, dtypes, missing values, class balance, correlations, distributions |
| 02 | `02_Preprocessing_Validation.ipynb` | Pipeline validation: zero-variance drop, correlation pruning, no-leakage scaling |
| 03 | `03_IsolationForest.ipynb` | IF training, anomaly score distribution, confusion matrix |
| 04 | `04_Autoencoder.ipynb` | AE training, loss curve, reconstruction error, side-by-side metrics comparison |

## What I learned

- **Train on clean traffic if you can.** With a normal-only training day, one simple threshold gave 0.90 recall. With attacks mixed into the
  training data, the same rule gave 0.14 on the synthetic sample.
- **One total hides the rare attacks.** The Isolation Forest finds 78% of all attack flows but only 14% of GoldenEye.

## Dependencies

- **Python** ≥ 3.10
- pandas, numpy, scikit-learn, matplotlib, seaborn, umap-learn, torch, jupyter, joblib
