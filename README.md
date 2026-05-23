# review-trust-modeling

Trust-weighted review fraud detection and evaluation pipeline built around recurrent neural networks, feature-based baselines, calibration analysis, and leakage auditing.

## What this repo shows

- Deep learning classifier with BiLSTM + attention + metadata features
- Balanced Random Forest baseline for comparison
- Threshold tuning, calibration, and error analysis
- Leak-safe evaluation pipeline for defensible holdout metrics

## Recommended headline results

- Advanced RNN holdout metrics: about 90.5% accuracy and 0.9656 ROC-AUC on the saved balanced evaluation split
- Leak-safe Random Forest holdout metrics: 84.57% accuracy and 0.8781 ROC-AUC on the large held-out test set

## Important note on rigor

Earlier high-ceiling results in this workspace, especially the 96% to 98% range, should be treated as experimental rather than final. Some runs were performed on balanced subsets and at least one threshold-calibration workflow fit calibration on the full evaluation set, which makes those numbers unsuitable as the main public claim.

The most defensible public result in this repository is the leak-safe pipeline result:

- Accuracy: 84.57%
- Weighted F1: 83.71%
- ROC-AUC: 87.81%

## Main files

- `rnn_classifier_advanced.py` - advanced BiLSTM + attention classifier
- `rnn_classifier.py` - baseline recurrent model
- `balanced_rf_classifier.py` - feature-based baseline
- `threshold24_full_evaluation.py` - threshold-focused diagnostics
- `calibration_and_leakage_audit.py` - calibration and leakage checks
- `ultimate_performance_pipeline_leak_safe.py` - leak-safe evaluation pipeline

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python rnn_classifier_advanced.py
python balanced_rf_classifier.py
python ultimate_performance_pipeline_leak_safe.py
```
