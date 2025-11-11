"""
Model Training Module for Spam Classification

Trains multiple classification models (Logistic Regression, Naive Bayes, SVM)
on spam/ham dataset using TF-IDF features. Saves trained models and vectorizer.

Usage:
    python train.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from joblib import dump
from preprocess import build_vectorizer

### ===== 固定參數 =====
DATA_PATH = "datasets/sms_spam_no_header.csv"
ALGOS = {
    "lr": LogisticRegression(max_iter=1000, n_jobs=None),
    "nb": MultinomialNB(),
    "svm": LinearSVC()
}
### ====================


def load_dataset(path):
    """
    Load and normalize spam/ham dataset from CSV.
    
    Handles both header and headerless CSVs. Automatically detects
    label and text columns and normalizes to ['label', 'text'].
    
    Args:
        path: Path to CSV file
        
    Returns:
        DataFrame with normalized columns ['label', 'text']
        
    Raises:
        ValueError: If label/text columns cannot be identified
    """
    df = pd.read_csv(path, encoding='utf-8', header=None)

    # 沒有 header → 兩欄：label, text
    if df.shape[1] == 2:
        df.columns = ["label", "text"]
        return df

    # 若有 header，嘗試找欄位
    text_col = None
    label_col = None
    for c in df.columns:
        if any(k in c.lower() for k in ["text", "message", "sms", "content"]):
            text_col = c
        if any(k in c.lower() for k in ["label", "class", "category"]):
            label_col = c

    if not text_col or not label_col:
        raise ValueError(f"❌ 找不到 label/text 欄位，欄位為: {df.columns}")

    df = df[[label_col, text_col]].dropna()
    df.columns = ["label", "text"]
    return df


def main():
    """
    Main training pipeline:
    1. Load and encode dataset
    2. Split into train/validation sets
    3. Train multiple models (LR, NB, SVM) with TF-IDF pipeline
    4. Save models, vectorizer, and label encoder
    5. Report performance and identify best model
    """
    os.makedirs("model", exist_ok=True)

    # 讀資料
    df = load_dataset(DATA_PATH)
    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    X = df["text"]

    # 儲存 label encoder
    dump(le, "model/label_encoder.joblib")

    # split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF
    # 不要先存 vectorizer！等 pipeline fit 完再存
    vectorizer = build_vectorizer(ngram=(1,2), min_df=2, max_df=0.95, stop_words='english')

    results = {}

    first = True
    for algo_name, algo in ALGOS.items():
        print(f"\n[Train] algo = {algo_name}")

        pipe = Pipeline([
            ('tfidf', vectorizer),
            ('clf', algo)
        ])

        pipe.fit(X_train, y_train)

        # ✅ 第一次模型訓練時保存已 fit TF-IDF
        if first:
            fitted_vec = pipe.named_steps["tfidf"]
            dump(fitted_vec, "model/vectorizer.joblib")
            first = False
            print("[Save] fitted vectorizer → model/vectorizer.joblib")

        # ✅ 保存該模型
        model_path = f"model/model-{algo_name}.joblib"
        dump(pipe, model_path)
        print(f"[Save] {model_path}")

        # 評估
        y_pred = pipe.predict(X_val)
        report = classification_report(y_val, y_pred, zero_division=0, output_dict=True)

        print(f"[Report:{algo_name}]")
        print(classification_report(y_val, y_pred, zero_division=0))

        results[algo_name] = report

    # 選最佳模型（macro F1）
    best = max(results.items(), key=lambda kv: kv[1]["macro avg"]["f1-score"])
    print(f"\n🏆 Best Model → {best[0]} | macroF1 = {best[1]['macro avg']['f1-score']:.4f}")


if __name__ == "__main__":
    main()
