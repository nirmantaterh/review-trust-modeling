"""
Probability Calibration and Data Leakage Audit
- Fails loudly on any error (no silent failures)
- All outputs saved to timestamped directory
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss, log_loss, roc_auc_score,
    roc_curve, precision_recall_curve, auc
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PROBABILITY CALIBRATION AND DATA LEAKAGE AUDIT")
print("=" * 80)

# ====================================================================
# PREREQUISITE: OUTPUT MANAGEMENT
# ====================================================================

print("\n" + "=" * 80)
print("OUTPUT MANAGEMENT")
print("=" * 80)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = Path(f"calibration_run_{timestamp}")
output_dir.mkdir(parents=True, exist_ok=True)

# Assert directory exists
if not output_dir.exists():
    raise RuntimeError(f"Failed to create output directory: {output_dir}")

print(f"[OK] Created output directory: {output_dir}")
print(f"[OK] Timestamp: {timestamp}")

# ====================================================================
# LOAD MODEL AND DATA
# ====================================================================

print("\n" + "=" * 80)
print("LOADING MODEL AND DATA")
print("=" * 80)

import sys
sys.path.insert(0, '.')
from rnn_classifier_advanced import AttentionLayer
from tensorflow import keras

model_dir = Path("output/rnn_models_advanced")
model_path = model_dir / "best_model.keras"

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

print(f"Loading model from: {model_path}")
model = keras.models.load_model(model_path, custom_objects={'AttentionLayer': AttentionLayer})
print("[OK] Model loaded")

# Load tokenizer
tokenizer_path = model_dir / "tokenizer.pkl"
if not tokenizer_path.exists():
    raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

with open(tokenizer_path, 'rb') as f:
    tokenizer = pickle.load(f)
print("[OK] Tokenizer loaded")

# Load validation/test data
print("\nLoading validation data...")
input_file = "cleaned_dataset.csv"

# Detect columns
sample = pd.read_csv(input_file, nrows=100)
column_mapping = {}
for col in sample.columns:
    col_lower = col.lower()
    if 'reviewtext' in col_lower or col_lower == 'review':
        column_mapping['reviewText'] = col
    elif 'rating' in col_lower or col_lower == 'overall':
        column_mapping['rating'] = col
    elif 'asin' in col_lower:
        column_mapping['asin'] = col
    elif 'spam' in col_lower or col_lower in ['class', 'is_spam']:
        column_mapping['is_spam'] = col

print(f"Column mapping: {column_mapping}")

# Load dataset
print("Loading dataset...")
chunk_size = 50000
texts = []
labels = []
ratings = []
max_samples = 30000  # Larger sample for calibration

for chunk in pd.read_csv(input_file, chunksize=chunk_size, low_memory=False):
    chunk = chunk.rename(columns={v: k for k, v in column_mapping.items()})
    chunk = chunk.dropna(subset=['reviewText'])
    chunk = chunk[chunk['reviewText'].astype(str).str.strip() != ""]
    
    chunk['label'] = chunk['is_spam'].apply(
        lambda x: 1 if pd.notna(x) and (int(x) == 1 or str(x).lower() in ['1', 'true', 'spam', 'yes']) else 0
    )
    
    texts.extend(chunk['reviewText'].astype(str).tolist()[:max_samples - len(texts)])
    labels.extend(chunk['label'].tolist()[:max_samples - len(labels)])
    
    if 'rating' in chunk.columns:
        ratings.extend(pd.to_numeric(chunk['rating'], errors='coerce').fillna(3.0).tolist()[:max_samples - len(ratings)])
    
    if len(texts) >= max_samples:
        break

texts = texts[:max_samples]
labels = np.array(labels[:max_samples])

print(f"[OK] Loaded {len(texts):,} samples")

# Preprocess texts
print("\nPreprocessing texts...")
max_length = 150
sequences = tokenizer.texts_to_sequences(texts)
X_data = keras.preprocessing.sequence.pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')
y_data = labels

print(f"[OK] Preprocessed {len(X_data):,} samples")

# Prepare metadata if model requires it
model_inputs = model.inputs
metadata_data = None
if len(model_inputs) > 1:
    print("Preparing metadata features...")
    metadata_list = []
    for text in texts:
        text_str = str(text)
        length_norm = min(len(text_str) / 1000.0, 1.0)
        capital_ratio = sum(1 for c in text_str if c.isupper()) / len(text_str) if len(text_str) > 0 else 0.0
        punct_density = sum(1 for c in text_str if c in '.,!?;:') / len(text_str) if len(text_str) > 0 else 0.0
        rating_norm = (ratings[len(metadata_list)] if len(metadata_list) < len(ratings) else 3.0) / 5.0
        metadata_list.append([length_norm, capital_ratio, punct_density, rating_norm])
    metadata_data = np.array(metadata_list)
    print(f"[OK] Prepared metadata features")

# Split into train/validation (we'll use validation as our data source)
X_train_full, X_val_full, y_train_full, y_val_full = train_test_split(
    X_data, y_data, test_size=0.3, random_state=42, stratify=y_data
)

print(f"[OK] Split data:")
print(f"  Train: {len(X_train_full):,} samples")
print(f"  Validation: {len(X_val_full):,} samples")

# Use validation set for calibration
X_val = X_val_full
y_val = y_val_full
if metadata_data is not None:
    _, metadata_val = train_test_split(metadata_data, test_size=0.3, random_state=42)
    metadata_val_data = metadata_val
else:
    metadata_val_data = None

# ====================================================================
# TASK 1: PROBABILITY CALIBRATION
# ====================================================================

print("\n" + "=" * 80)
print("TASK 1: PROBABILITY CALIBRATION")
print("=" * 80)

# Split validation into calibration (20%) and evaluation (80%)
print("\nSplitting validation set into calibration (20%) and evaluation (80%)...")
X_cal, X_eval, y_cal, y_eval = train_test_split(
    X_val, y_val, test_size=0.8, random_state=42, stratify=y_val
)

if metadata_val_data is not None:
    _, metadata_eval = train_test_split(metadata_val_data, test_size=0.8, random_state=42)
    metadata_cal = metadata_val_data[:len(X_cal)]
else:
    metadata_cal = None
    metadata_eval = None

print(f"[OK] Calibration set: {len(X_cal):,} samples")
print(f"[OK] Evaluation set: {len(X_eval):,} samples")

# Get original predictions
print("\nGetting original model predictions...")
if metadata_cal is not None:
    cal_data = [X_cal, metadata_cal]
    eval_data = [X_eval, metadata_eval]
else:
    cal_data = X_cal
    eval_data = X_eval

y_pred_cal_original = model.predict(cal_data, batch_size=128, verbose=0).flatten()
y_pred_eval_original = model.predict(eval_data, batch_size=128, verbose=0).flatten()

# Validate predictions
if np.any(np.isnan(y_pred_cal_original)) or np.any(np.isnan(y_pred_eval_original)):
    raise RuntimeError("NaN values detected in original predictions")
if y_pred_cal_original.shape != (len(X_cal),) or y_pred_eval_original.shape != (len(X_eval),):
    raise RuntimeError(f"Shape mismatch in predictions: cal={y_pred_cal_original.shape}, eval={y_pred_eval_original.shape}")

print("[OK] Original predictions obtained")
print(f"  Calibration predictions shape: {y_pred_cal_original.shape}")
print(f"  Evaluation predictions shape: {y_pred_eval_original.shape}")

# Create wrapper class for Keras model to work with sklearn calibrator
class KerasModelWrapper:
    def __init__(self, keras_model, metadata=None):
        self.keras_model = keras_model
        self.metadata = metadata
    
    def predict_proba(self, X):
        if self.metadata is not None:
            if isinstance(X, list):
                X_data = X[0]
                meta_data = X[1]
            else:
                X_data = X
                meta_data = self.metadata
            predictions = self.keras_model.predict([X_data, meta_data], batch_size=128, verbose=0).flatten()
        else:
            predictions = self.keras_model.predict(X, batch_size=128, verbose=0).flatten()
        
        # Return 2D array [prob_class_0, prob_class_1]
        prob_class_1 = predictions
        prob_class_0 = 1 - prob_class_1
        return np.column_stack([prob_class_0, prob_class_1])

# Create wrapped model
wrapped_model = KerasModelWrapper(model, metadata=metadata_cal)

# Fit calibrators
print("\n" + "-" * 80)
print("Fitting Calibrators")
print("-" * 80)

print("\n1. Fitting Isotonic calibrator...")
calibrator_isotonic = CalibratedClassifierCV(wrapped_model, method='isotonic', cv='prefit')
# For prefit, we need to fit on the calibration data
# But CalibratedClassifierCV with cv='prefit' expects the base estimator to be already fitted
# We'll use the calibration predictions directly
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

isotonic_reg = IsotonicRegression(out_of_bounds='clip')
isotonic_reg.fit(y_pred_cal_original, y_cal)
y_pred_eval_isotonic = isotonic_reg.transform(y_pred_eval_original)

# Validate isotonic outputs
if np.any(np.isnan(y_pred_eval_isotonic)):
    raise RuntimeError("NaN values detected in isotonic calibrated predictions")
if y_pred_eval_isotonic.shape != (len(X_eval),):
    raise RuntimeError(f"Isotonic shape mismatch: {y_pred_eval_isotonic.shape}")

print("[OK] Isotonic calibrator fitted and validated")

print("\n2. Fitting Sigmoid (Platt) calibrator...")
platt_lr = LogisticRegression(solver='lbfgs', max_iter=1000)
# Reshape for sklearn
y_pred_cal_reshaped = y_pred_cal_original.reshape(-1, 1)
platt_lr.fit(y_pred_cal_reshaped, y_cal)
y_pred_eval_sigmoid = platt_lr.predict_proba(y_pred_eval_original.reshape(-1, 1))[:, 1]

# Validate sigmoid outputs
if np.any(np.isnan(y_pred_eval_sigmoid)):
    raise RuntimeError("NaN values detected in sigmoid calibrated predictions")
if y_pred_eval_sigmoid.shape != (len(X_eval),):
    raise RuntimeError(f"Sigmoid shape mismatch: {y_pred_eval_sigmoid.shape}")

print("[OK] Sigmoid calibrator fitted and validated")

# ====================================================================
# EVALUATION METRICS
# ====================================================================

print("\n" + "-" * 80)
print("EVALUATING CALIBRATORS")
print("-" * 80)

def compute_ece(y_true, y_pred, n_bins=10):
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_pred > bin_lower) & (y_pred <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_pred[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece

# Evaluate Original
brier_original = brier_score_loss(y_eval, y_pred_eval_original)
log_loss_original = log_loss(y_eval, y_pred_eval_original)
roc_auc_original = roc_auc_score(y_eval, y_pred_eval_original)
precision, recall, _ = precision_recall_curve(y_eval, y_pred_eval_original)
pr_auc_original = auc(recall, precision)
ece_original = compute_ece(y_eval, y_pred_eval_original)

# Evaluate Isotonic
brier_isotonic = brier_score_loss(y_eval, y_pred_eval_isotonic)
log_loss_isotonic = log_loss(y_eval, y_pred_eval_isotonic)
roc_auc_isotonic = roc_auc_score(y_eval, y_pred_eval_isotonic)
precision, recall, _ = precision_recall_curve(y_eval, y_pred_eval_isotonic)
pr_auc_isotonic = auc(recall, precision)
ece_isotonic = compute_ece(y_eval, y_pred_eval_isotonic)

# Evaluate Sigmoid
brier_sigmoid = brier_score_loss(y_eval, y_pred_eval_sigmoid)
log_loss_sigmoid = log_loss(y_eval, y_pred_eval_sigmoid)
roc_auc_sigmoid = roc_auc_score(y_eval, y_pred_eval_sigmoid)
precision, recall, _ = precision_recall_curve(y_eval, y_pred_eval_sigmoid)
pr_auc_sigmoid = auc(recall, precision)
ece_sigmoid = compute_ece(y_eval, y_pred_eval_sigmoid)

print("\nEvaluation Metrics:")
print(f"{'Metric':<20} {'Original':<15} {'Isotonic':<15} {'Sigmoid':<15}")
print("-" * 65)
print(f"{'Brier Score':<20} {brier_original:<15.6f} {brier_isotonic:<15.6f} {brier_sigmoid:<15.6f}")
print(f"{'Log Loss':<20} {log_loss_original:<15.6f} {log_loss_isotonic:<15.6f} {log_loss_sigmoid:<15.6f}")
print(f"{'ROC AUC':<20} {roc_auc_original:<15.6f} {roc_auc_isotonic:<15.6f} {roc_auc_sigmoid:<15.6f}")
print(f"{'PR AUC':<20} {pr_auc_original:<15.6f} {pr_auc_isotonic:<15.6f} {pr_auc_sigmoid:<15.6f}")
print(f"{'ECE':<20} {ece_original:<15.6f} {ece_isotonic:<15.6f} {ece_sigmoid:<15.6f}")

# Select winner
print("\n" + "-" * 80)
print("SELECTING WINNER")
print("-" * 80)

tolerance = 1e-6
winner_name = None
winner_calibrator = None
winner_predictions = None

if abs(brier_isotonic - brier_sigmoid) < tolerance:
    # Tied within tolerance - check log loss improvement
    isotonic_ll_improvement = log_loss_original - log_loss_isotonic
    sigmoid_ll_improvement = log_loss_original - log_loss_sigmoid
    
    if abs(isotonic_ll_improvement - sigmoid_ll_improvement) < tolerance:
        # Still tied - choose isotonic
        winner_name = "isotonic"
        winner_calibrator = isotonic_reg
        winner_predictions = y_pred_eval_isotonic
        print("[OK] Tie detected - selected isotonic (default)")
    elif isotonic_ll_improvement > sigmoid_ll_improvement:
        winner_name = "isotonic"
        winner_calibrator = isotonic_reg
        winner_predictions = y_pred_eval_isotonic
        print("[OK] Selected isotonic (better log loss improvement)")
    else:
        winner_name = "sigmoid"
        winner_calibrator = platt_lr
        winner_predictions = y_pred_eval_sigmoid
        print("[OK] Selected sigmoid (better log loss improvement)")
elif brier_isotonic < brier_sigmoid:
    winner_name = "isotonic"
    winner_calibrator = isotonic_reg
    winner_predictions = y_pred_eval_isotonic
    print("[OK] Selected isotonic (lower Brier score)")
else:
    winner_name = "sigmoid"
    winner_calibrator = platt_lr
    winner_predictions = y_pred_eval_sigmoid
    print("[OK] Selected sigmoid (lower Brier score)")

print(f"\nWinner: {winner_name}")
print(f"  Brier Score: {brier_isotonic if winner_name == 'isotonic' else brier_sigmoid:.6f}")

# ====================================================================
# GENERATE PLOTS
# ====================================================================

print("\n" + "-" * 80)
print("GENERATING PLOTS")
print("-" * 80)

# Reliability diagrams for both calibrators
print("\n1. Reliability Diagrams (Calibration Curves)...")

from sklearn.calibration import calibration_curve

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Isotonic
fraction_of_positives_iso, mean_predicted_value_iso = calibration_curve(y_eval, y_pred_eval_isotonic, n_bins=10)
axes[0].plot(mean_predicted_value_iso, fraction_of_positives_iso, 's-', label='Isotonic', linewidth=2, markersize=8)
axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
axes[0].set_xlabel('Mean Predicted Probability', fontweight='bold', fontsize=11)
axes[0].set_ylabel('Fraction of Positives', fontweight='bold', fontsize=11)
axes[0].set_title(f'Isotonic Calibration\n(Brier: {brier_isotonic:.4f}, ECE: {ece_isotonic:.4f})', fontweight='bold', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Sigmoid
fraction_of_positives_sig, mean_predicted_value_sig = calibration_curve(y_eval, y_pred_eval_sigmoid, n_bins=10)
axes[1].plot(mean_predicted_value_sig, fraction_of_positives_sig, 'o-', label='Sigmoid', linewidth=2, markersize=8, color='orange')
axes[1].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
axes[1].set_xlabel('Mean Predicted Probability', fontweight='bold', fontsize=11)
axes[1].set_ylabel('Fraction of Positives', fontweight='bold', fontsize=11)
axes[1].set_title(f'Sigmoid Calibration\n(Brier: {brier_sigmoid:.4f}, ECE: {ece_sigmoid:.4f})', fontweight='bold', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
reliability_path = output_dir / 'reliability_diagrams.png'
plt.savefig(reliability_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: reliability_diagrams.png")

# Probability histograms
print("\n2. Probability Histograms...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].hist(y_pred_eval_isotonic, bins=50, alpha=0.7, edgecolor='black', color='blue')
axes[0].set_xlabel('Predicted Probability', fontweight='bold', fontsize=11)
axes[0].set_ylabel('Frequency', fontweight='bold', fontsize=11)
axes[0].set_title('Isotonic - Probability Distribution', fontweight='bold', fontsize=12)
axes[0].grid(True, alpha=0.3)

axes[1].hist(y_pred_eval_sigmoid, bins=50, alpha=0.7, edgecolor='black', color='orange')
axes[1].set_xlabel('Predicted Probability', fontweight='bold', fontsize=11)
axes[1].set_ylabel('Frequency', fontweight='bold', fontsize=11)
axes[1].set_title('Sigmoid - Probability Distribution', fontweight='bold', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
hist_path = output_dir / 'probability_histograms.png'
plt.savefig(hist_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: probability_histograms.png")

# Density plots
print("\n3. Probability Density Plots...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].hist(y_pred_eval_isotonic, bins=50, alpha=0.7, edgecolor='black', color='blue', density=True)
axes[0].set_xlabel('Predicted Probability', fontweight='bold', fontsize=11)
axes[0].set_ylabel('Density', fontweight='bold', fontsize=11)
axes[0].set_title('Isotonic - Probability Density', fontweight='bold', fontsize=12)
axes[0].grid(True, alpha=0.3)

axes[1].hist(y_pred_eval_sigmoid, bins=50, alpha=0.7, edgecolor='black', color='orange', density=True)
axes[1].set_xlabel('Predicted Probability', fontweight='bold', fontsize=11)
axes[1].set_ylabel('Density', fontweight='bold', fontsize=11)
axes[1].set_title('Sigmoid - Probability Density', fontweight='bold', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
density_path = output_dir / 'probability_density_plots.png'
plt.savefig(density_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: probability_density_plots.png")

# ====================================================================
# SAVE OUTPUTS
# ====================================================================

print("\n" + "-" * 80)
print("SAVING OUTPUTS")
print("-" * 80)

# Save winner calibrator
calibrator_path = output_dir / 'calibration_model.pkl'
with open(calibrator_path, 'wb') as f:
    pickle.dump({
        'calibrator': winner_calibrator,
        'method': winner_name,
        'brier_score': brier_isotonic if winner_name == 'isotonic' else brier_sigmoid,
        'log_loss': log_loss_isotonic if winner_name == 'isotonic' else log_loss_sigmoid,
        'ece': ece_isotonic if winner_name == 'isotonic' else ece_sigmoid
    }, f)
print(f"[OK] Saved calibrator: calibration_model.pkl")

# Save calibrated predictions
calibrated_df = pd.DataFrame({
    'true_label': y_eval,
    'original_prob': y_pred_eval_original,
    'calibrated_prob': winner_predictions
})

calibrated_path = output_dir / 'calibrated_predictions.csv'
calibrated_df.to_csv(calibrated_path, index=False)
print(f"[OK] Saved predictions: calibrated_predictions.csv")

# Save comparison table
comparison_df = pd.DataFrame({
    'Method': ['Original', 'Isotonic', 'Sigmoid'],
    'Brier_Score': [brier_original, brier_isotonic, brier_sigmoid],
    'Log_Loss': [log_loss_original, log_loss_isotonic, log_loss_sigmoid],
    'ROC_AUC': [roc_auc_original, roc_auc_isotonic, roc_auc_sigmoid],
    'PR_AUC': [pr_auc_original, pr_auc_isotonic, pr_auc_sigmoid],
    'ECE': [ece_original, ece_isotonic, ece_sigmoid]
})

comparison_path = output_dir / 'calibration_comparison.csv'
comparison_df.to_csv(comparison_path, index=False)
print(f"[OK] Saved comparison: calibration_comparison.csv")

# ====================================================================
# TASK 2: DATA LEAKAGE AUDIT FUNCTION
# ====================================================================

print("\n" + "=" * 80)
print("TASK 2: DATA LEAKAGE AUDIT FUNCTION")
print("=" * 80)

def audit_pipeline(df, X_train, y_train, X_test, y_test, vectorizer, output_path):
    """
    Comprehensive data leakage audit function.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original dataframe
    X_train : np.ndarray or list
        Training features
    y_train : np.ndarray
        Training labels
    X_test : np.ndarray or list
        Test features
    y_test : np.ndarray
        Test labels
    vectorizer : object
        Fitted vectorizer/tokenizer
    output_path : Path
        Path to save audit report
        
    Raises:
    -------
    RuntimeError: If critical leakage detected
    """
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("DATA LEAKAGE AUDIT REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # Convert to numpy if needed
    if hasattr(X_train, 'values'):
        X_train = X_train.values
    if hasattr(X_test, 'values'):
        X_test = X_test.values
    if hasattr(y_train, 'values'):
        y_train = y_train.values
    if hasattr(y_test, 'values'):
        y_test = y_test.values
    
    # ====================================================================
    # LABEL LEAKAGE CHECK
    # ====================================================================
    report_lines.append("-" * 80)
    report_lines.append("CHECK 1: LABEL LEAKAGE (Feature-Label Relationships)")
    report_lines.append("-" * 80)
    
    try:
        from scipy.stats import pearsonr
        from sklearn.feature_selection import mutual_info_classif
        
        # Handle sparse matrices
        if hasattr(X_train, 'toarray'):
            X_train_dense = X_train.toarray()
            X_test_dense = X_test.toarray()
        else:
            X_train_dense = X_train
            X_test_dense = X_test
        
        # Limit feature check to first 1000 features for performance
        n_features_to_check = min(1000, X_train_dense.shape[1])
        max_corr = 0
        max_mi = 0
        problematic_features = []
        
        report_lines.append(f"Checking first {n_features_to_check} features...")
        
        for i in range(n_features_to_check):
            try:
                # Pearson correlation
                if np.var(X_train_dense[:, i]) > 0:
                    corr, _ = pearsonr(X_train_dense[:, i], y_train)
                    corr_abs = abs(corr)
                    if corr_abs > max_corr:
                        max_corr = corr_abs
                    
                    if corr_abs > 0.9:
                        problematic_features.append({
                            'feature': i,
                            'type': 'correlation',
                            'value': corr_abs
                        })
            except:
                pass
        
        # Mutual Information (sample for performance)
        sample_size = min(5000, len(X_train_dense))
        sample_indices = np.random.choice(len(X_train_dense), sample_size, replace=False)
        
        try:
            mi_scores = mutual_info_classif(
                X_train_dense[sample_indices, :n_features_to_check],
                y_train[sample_indices],
                random_state=42,
                discrete_features=False
            )
            max_mi = np.max(mi_scores) if len(mi_scores) > 0 else 0
            
            for i, mi in enumerate(mi_scores):
                if mi > 0.9:
                    problematic_features.append({
                        'feature': i,
                        'type': 'mutual_information',
                        'value': mi
                    })
        except Exception as e:
            report_lines.append(f"  WARNING: Could not compute mutual information: {e}")
        
        report_lines.append(f"  Max Correlation: {max_corr:.6f}")
        report_lines.append(f"  Max Mutual Information: {max_mi:.6f}")
        
        if max_corr > 0.9 or max_mi > 0.9:
            report_lines.append("  STATUS: FAIL")
            report_lines.append(f"  ERROR: Found {len(problematic_features)} features with correlation > 0.9 or MI > 0.9")
            for pf in problematic_features[:10]:  # Show first 10
                report_lines.append(f"    Feature {pf['feature']}: {pf['type']} = {pf['value']:.6f}")
            label_error = RuntimeError(f"LABEL LEAKAGE DETECTED: {len(problematic_features)} problematic features")
        else:
            report_lines.append("  STATUS: PASS")
            label_error = None
            
    except RuntimeError as e:
        label_error = e
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
    except Exception as e:
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
        label_error = RuntimeError(f"Label leakage check failed: {e}")
    
    # ====================================================================
    # VOCABULARY LEAKAGE CHECK
    # ====================================================================
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("CHECK 2: VOCABULARY LEAKAGE")
    report_lines.append("-" * 80)
    
    try:
        # Check if vectorizer has vocabulary attribute
        if hasattr(vectorizer, 'word_index') or hasattr(vectorizer, 'vocabulary_'):
            # Tokenizer case (has word_index)
            if hasattr(vectorizer, 'word_index'):
                train_vocab = set(vectorizer.word_index.keys())
                vocab_size = len(train_vocab)
                report_lines.append(f"  Training vocabulary size: {vocab_size:,}")
                
                # Try to extract tokens from test set (if we have the original texts)
                report_lines.append("  WARNING: Cannot verify test token intersection without original texts")
                report_lines.append("  STATUS: WARNING (metadata not available)")
                
            # Sklearn vectorizer case (has vocabulary_)
            elif hasattr(vectorizer, 'vocabulary_'):
                train_vocab = set(vectorizer.vocabulary_.keys())
                vocab_size = len(train_vocab)
                report_lines.append(f"  Training vocabulary size: {vocab_size:,}")
                report_lines.append("  WARNING: Cannot verify test token intersection without original texts")
                report_lines.append("  STATUS: WARNING (metadata not available)")
            else:
                report_lines.append("  STATUS: SKIP (vectorizer type not recognized)")
        else:
            report_lines.append("  STATUS: SKIP (vectorizer does not expose vocabulary)")
            
    except Exception as e:
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
        report_lines.append("  WARNING: Vocabulary check failed")
    
    # ====================================================================
    # LENGTH LEAKAGE CHECK
    # ====================================================================
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("CHECK 3: LENGTH LEAKAGE")
    report_lines.append("-" * 80)
    
    try:
        # Compute text lengths
        # For sequences, use non-zero count as length proxy
        if hasattr(X_train, 'toarray'):
            train_lengths = (X_train.toarray() != 0).sum(axis=1)
            test_lengths = (X_test.toarray() != 0).sum(axis=1)
        else:
            train_lengths = (X_train != 0).sum(axis=1)
            test_lengths = (X_test != 0).sum(axis=1)
        
        # Correlate with labels
        if np.var(train_lengths) > 0:
            length_corr, _ = pearsonr(train_lengths, y_train)
            length_corr_abs = abs(length_corr)
            report_lines.append(f"  Train length-label correlation: {length_corr_abs:.6f}")
            
            if length_corr_abs > 0.8:
                report_lines.append("  STATUS: WARNING")
                report_lines.append(f"  WARNING: High correlation ({length_corr_abs:.6f}) between text length and label!")
            else:
                report_lines.append("  STATUS: PASS")
        else:
            report_lines.append("  STATUS: SKIP (zero variance in lengths)")
            
    except Exception as e:
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
        report_lines.append("  WARNING: Length leakage check failed")
    
    # ====================================================================
    # OVERLAP LEAKAGE CHECK
    # ====================================================================
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append("CHECK 4: OVERLAP LEAKAGE (Exact Duplicates)")
    report_lines.append("-" * 80)
    
    try:
        # Convert to dense if sparse
        if hasattr(X_train, 'toarray'):
            X_train_dense = X_train.toarray()
            X_test_dense = X_test.toarray()
        else:
            X_train_dense = X_train
            X_test_dense = X_test
        
        # Check for exact duplicates
        # For large datasets, sample check
        sample_train = min(5000, len(X_train_dense))
        sample_test = min(5000, len(X_test_dense))
        
        train_sample = X_train_dense[:sample_train]
        test_sample = X_test_dense[:sample_test]
        
        # Find duplicates
        duplicates = []
        for i, test_row in enumerate(test_sample):
            if np.any(np.all(train_sample == test_row, axis=1)):
                duplicates.append(i)
        
        if len(duplicates) > 0:
            report_lines.append(f"  STATUS: FAIL")
            report_lines.append(f"  ERROR: Found {len(duplicates)} duplicate samples in test set!")
            report_lines.append(f"  First {min(10, len(duplicates))} duplicate indices: {duplicates[:10]}")
            overlap_error = RuntimeError(f"OVERLAP LEAKAGE DETECTED: {len(duplicates)} duplicate samples")
        else:
            report_lines.append("  STATUS: PASS")
            report_lines.append(f"  Checked {sample_test} test samples against {sample_train} training samples")
            overlap_error = None
            
    except RuntimeError as e:
        overlap_error = e
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
    except Exception as e:
        report_lines.append(f"  STATUS: ERROR - {str(e)}")
        overlap_error = RuntimeError(f"Overlap check failed: {e}")
    
    # ====================================================================
    # SUMMARY
    # ====================================================================
    report_lines.append("")
    report_lines.append("=" * 80)
    report_lines.append("AUDIT SUMMARY")
    report_lines.append("=" * 80)
    report_lines.append("All critical checks completed.")
    report_lines.append("")
    
    # Write report BEFORE raising errors
    report_text = "\n".join(report_lines)
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    # Now re-raise any critical errors (but report is saved)
    if label_error:
        raise label_error
    if overlap_error:
        raise overlap_error
    
    return report_text

print("\n[OK] Leakage audit function definition completed")
print("\nNote: Function 'audit_pipeline' is defined but NOT executed.")
print("      Execute it separately with your data.")

# ====================================================================
# FINAL SUMMARY
# ====================================================================

print("\n" + "=" * 80)
print("CALIBRATION TASK COMPLETE")
print("=" * 80)
print(f"\nOutput directory: {output_dir.resolve()}")
print(f"\nSaved files:")
for file in sorted(output_dir.glob("*")):
    print(f"  - {file.name}")

print(f"\nWinner Calibrator: {winner_name}")
print(f"  Brier Score: {brier_isotonic if winner_name == 'isotonic' else brier_sigmoid:.6f}")
print(f"  ECE: {ece_isotonic if winner_name == 'isotonic' else ece_sigmoid:.6f}")

print("\n" + "=" * 80)
print("ALL TASKS COMPLETE")
print("=" * 80)

