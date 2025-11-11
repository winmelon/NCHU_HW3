# Proposal 0001 — Preprocess & Vectorize Module

## 動機
建立可重用、可測試的文本前處理與向量化模組，提供訓練與 UI 共用。

## 範圍
- `preprocess.py`：clean_text(), build_vectorizer(), get_stopwords()
- 產物：`model/vectorizer.joblib`

## 驗收標準 (AC)
- AC1：能將原始資料轉為 TF-IDF 稀疏矩陣（可設定 ngram、min_df）。
- AC2：能在訓練與推論共用同一個 vectorizer。
- AC3：中文/英文/符號處理基本健壯（以英文數據為主，兼容一般符號）。

## 風險
- 語言/符號多樣 → 先以英數為主；中文符號做最基本清理。

## 影響面
- `train.py`、`ui_streamlit.py` 依賴此模組。

## 測試方式
- 用小樣本文跑 `build_vectorizer().fit_transform()` 不報錯。
