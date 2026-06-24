# Review Trust Modeling

Fake review detection pipeline on 26.7M Amazon product reviews. Built around a BiLSTM + Attention classifier with metadata fusion, a Balanced Random Forest baseline, and a rigorous leak-safe evaluation protocol.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-blue)

---

## Problem

Detecting fake or incentivized reviews at scale. Labels are derived from verified-purchase flags and behavioral signals. The challenge: severe class imbalance, text-only signals are weak in isolation, and naive evaluation pipelines leak future data into training.

---

## Dataset

- **Source**: Amazon product reviews (McAuley et al.)
- **Scale**: ~26.7M reviews
- **Features used**: review text, star rating, verified purchase flag, review length, helpfulness votes

---

## Model Architecture

### Advanced BiLSTM Classifier (`rnn_classifier_advanced.py`)

```
Input (text + metadata)
    │
    ├── Text branch
    │       ├── GloVe embeddings (100d, pretrained)
    │       ├── Bidirectional LSTM × 2
    │       └── Multi-head Attention
    │
    └── Metadata branch
            └── Dense (rating, length, verified_purchase, helpfulness)
                         │
              Concatenate + Dense → Sigmoid
```

### Baselines
- **Balanced Random Forest** — TF-IDF features + metadata, SMOTE oversampling
- **Threshold-tuned pipeline** — post-hoc calibration on validation set

---

## Results

| Model | Accuracy | F1 (weighted) | ROC-AUC |
|-------|----------|---------------|---------|
| Advanced BiLSTM + Attention | **90.5%** | — | **0.9656** |
| Leak-safe Random Forest | 84.57% | 83.71% | 0.8781 |

The leak-safe pipeline result (84.57% / 87.81% AUC) is the conservative public benchmark — calibration fitted strictly on held-out data, no target leakage from future reviews.

---

## Stack

| Component | Library |
|-----------|---------|
| Deep learning | TensorFlow / Keras |
| Embeddings | GloVe 100d |
| Baseline | scikit-learn (Random Forest, SMOTE) |
| Evaluation | sklearn metrics, calibration_curve |
| Visualization | matplotlib, seaborn |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Run

```bash
# Advanced BiLSTM + Attention
python rnn_classifier_advanced.py

# Balanced Random Forest baseline
python balanced_rf_classifier.py

# Leak-safe evaluation (main benchmark)
python ultimate_performance_pipeline_leak_safe.py

# Calibration + leakage audit
python calibration_and_leakage_audit.py
```

---

## Files

| File | Purpose |
|------|---------|
| `rnn_classifier_advanced.py` | BiLSTM + Attention + GloVe + metadata |
| `rnn_classifier.py` | Baseline recurrent model |
| `balanced_rf_classifier.py` | Feature-based baseline |
| `threshold24_full_evaluation.py` | Threshold diagnostics |
| `calibration_and_leakage_audit.py` | Calibration checks + leakage detection |
| `ultimate_performance_pipeline_leak_safe.py` | Final benchmark (leak-safe) |
