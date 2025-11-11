# Project: Email/SMS Spam Classification (OpenSpec)

## 1. 背景與目標
- 目標：重現並擴充《Hands-On AI for Cybersecurity》Ch3 的簡訊/郵件垃圾偵測，提供可部署的前後端（CLI/Streamlit）。
- 範疇：資料前處理、向量化、訓練（LR/NB/SVM）、評估（指標與圖表）、可視化（Streamlit）、工作流文件化。
- 不在範疇：大型語言模型、深度學習架構（非必要）。

## 2. 需求與成功指標
- 功能性：
  - 提供 `preprocess.py / train.py / evaluate.py` 可重現訓練與評估。
  - Streamlit 可輸入文字並回傳 spam/ham 與機率/信心。
- 品質性：
  - F1（macro）與 spam 類別 Recall >= 可接受 baseline（以 NB/LR 合理表現為主）。
  - README 完整（安裝、執行、部署）。
  - OpenSpec 文件完整（本檔 + proposals + AGENTS 流程）。
- 交付：
  - GitHub repo + 線上 Streamlit demo。

## 3. 技術棧與約定
- 語言：Python 3.10+
- 函式庫：pandas, scikit-learn, nltk, streamlit, matplotlib, seaborn, joblib
- 資料：`Chapter03/datasets/sms_spam_no_header.csv`（兩欄：label,text 或類似）
- 規範：
  - 檔名：snake_case
  - 模型輸出：`model/vectorizer.joblib`, `model/model-<algo>.joblib`, `model/label_encoder.joblib`
  - 隨機種子：`random_state=42`
  - 日誌/印出：關鍵步驟標準輸出

## 4. 系統設計（高層）
- Pipeline：
  1) 讀取資料 → 清理（lowercase、移除符號、去停用詞）→ tokenization → TF-IDF
  2) 訓練：LogisticRegression / MultinomialNB / LinearSVC（三選二以上）
  3) 儲存：vectorizer + model + label encoder
  4) 評估：Accuracy/Precision/Recall/F1、ROC（可行者）與混淆矩陣
  5) UI：Streamlit 輸入文字 → 載入 model+vectorizer → 預測

## 5. 風險與緩解
- 資料欄位名稱不一致 → 在 `train.py` 提供 `--text-col --label-col` 參數。
- SVM 無 `predict_proba` → 以 decision_function 正規化成信心分數。
- 部署空間限制 → 僅保存最小必要檔案；需求檔精簡。

## 6. 里程碑
- M1：OpenSpec 文件完成（今日）
- M2：Core Pipeline 可跑（今日）
- M3：評估與圖表（今日）
- M4：Streamlit 本地可跑（今日）
- M5：Streamlit 雲端部署（明日）
