"""
Model Evaluation Module for Spam Classification

Evaluates trained models on test data and generates:
- Classification report (precision, recall, F1)
- Confusion matrix visualization
- ROC curve (for models with predict_proba)

Usage:
    python evaluate.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, classification_report
)
from sklearn.model_selection import train_test_split
from joblib import load

### ====== 固定參數 ======
DATA_PATH = "datasets/sms_spam_no_header.csv"  # 依你的實際路徑
MODEL_NAME = "lr"
### ======================

LABEL_COL_CANDIDATES = ["label", "class", "category"]
TEXT_COL_CANDIDATES  = ["text", "message", "sms", "content"]

def load_dataset(path):
    """
    Load and normalize dataset for evaluation.
    
    Args:
        path: Path to CSV file
        
    Returns:
        DataFrame with ['label', 'text'] columns
        
    Raises:
        ValueError: If required columns not found
    """
    df = pd.read_csv(path, encoding='utf-8', header=None)
    # 如果只有兩欄，假設是 label, text
    if df.shape[1] == 2:
        df.columns = ["label", "text"]
        return df
    else:
        # 嘗試找欄位名
        text_col = None
        label_col = None
        for c in df.columns:
            if any(k in c.lower() for k in TEXT_COL_CANDIDATES):
                text_col = c
            if any(k in c.lower() for k in LABEL_COL_CANDIDATES):
                label_col = c

        if not text_col or not label_col:
            raise ValueError(f"❌ 找不到文字/標籤欄位，原始欄位 = {df.columns}")

        df = df[[label_col, text_col]].dropna()
        df.columns = ["label", "text"]
        return df

def plot_confusion(y_true, y_pred, labels, out_path):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(values_format='d')
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def try_plot_roc(model, X_val, y_val, out_path):
    """Generate ROC curve if model supports probability predictions."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
        plt.plot([0,1], [0,1], linestyle='--')
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        return True
    return False

def main():
    """
    Main evaluation pipeline:
    1. Load test data and trained model
    2. Generate predictions
    3. Calculate metrics and save report
    4. Generate confusion matrix and ROC curve plots
    """
    df = load_dataset(DATA_PATH)

    le = load('model/label_encoder.joblib')
    model = load(f'model/model-{MODEL_NAME}.joblib')

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], le.transform(df["label"]),
        test_size=0.2, random_state=42, stratify=le.transform(df["label"])
    )

    y_pred = model.predict(X_val)

    os.makedirs("artifacts", exist_ok=True)
    report = classification_report(y_val, y_pred, target_names=le.classes_, zero_division=0)
    print(report)

    with open(f"artifacts/report-{MODEL_NAME}.txt", "w") as f:
        f.write(report)

    plot_confusion(y_val, y_pred, le.classes_, f"artifacts/cm-{MODEL_NAME}.png")

    if not try_plot_roc(model, X_val, y_val, f"artifacts/roc-{MODEL_NAME}.png"):
        print("⚠️ 此模型不支援 predict_proba，略過 ROC")

if __name__ == "__main__":
    main()
