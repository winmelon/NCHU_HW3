# 📧 Spam/Ham Classification System# 2025ML-spamEmail

A complete machine learning pipeline for SMS spam detection with interactive visualization dashboard.Spam/ham 文本分類，採用 OpenSpec 工作流與傳統 ML（LR/NB/SVM）。

Demo（Streamlit）：https://2025spamemail.streamlit.app/

**Demo**: https://2025spamemail.streamlit.app/

## 環境

## 🎯 Project Overview```bash

python -m venv .venv

This project implements a robust text classification system that distinguishes between spam and legitimate (ham) SMS messages using OpenSpec workflow and traditional ML algorithms (Logistic Regression, Naive Bayes, SVM).source .venv/bin/activate

pip install -U pip

### Key Featurespip install -r requirements.txt

````

- **ML Pipeline (35%)**: Complete data preprocessing, training, and evaluation pipeline## 訓練與評估

- **Visualization & Interpretability (20%)**: Interactive Streamlit dashboard with comprehensive plots```bash

- **Documentation (20%)**: Full OpenSpec compliance with project.md, AGENTS.md, and proposals複製程式碼

- **OpenSpec Workflow (25%)**: Structured development with complete workflow tracepython src/train.py --data Chapter03/datasets/sms_spam_no_header.csv --algos lr,nb,svm

python src/evaluate.py --data Chapter03/datasets/sms_spam_no_header.csv --algo lr

## 🚀 Quick Start```

輸出：

### Installationmodel/：vectorizer、model-*.joblib、label_encoder

artifacts/：confusion matrix、roc、report

```bash

# Create virtual environment## Streamlit

python -m venv hw3```bash

hw3\Scripts\activate  # Windows複製程式碼

streamlit run src/ui_streamlit.py

# Install dependencies專案結構

pip install -U pipcss

pip install -r requirements.txt複製程式碼

```openspec/ (project.md, AGENTS.md, proposals/)

src/ (preprocess, train, evaluate, ui_streamlit)

### Usagemodel/, artifacts/

````

**1. Train Models**## OpenSpec

````bash

python src\train.py需求、範圍：見 openspec/project.md

```工作流：見 openspec/AGENTS.md

Outputs: `model/` directory with vectorizer, trained models (lr/nb/svm), label encoder變更提案：openspec/proposals/0001-preprocess-module.md



**2. Evaluate Models**
```bash
python src\evaluate.py
````

Outputs: `artifacts/` directory with confusion matrix, ROC curve, classification report

**3. Launch Dashboard**

```bash
streamlit run src\ui_streamlit.py
```

## 📁 Project Structure

```
hw3-1/
├── README.md                          # This file (20% documentation)
├── requirements.txt                   # Dependencies
│
├── datasets/                          # Data (35% ML pipeline - data prep)
│   ├── sms_spam_no_header.csv        # Main dataset
│   └── origin/
│       └── sms_spam_clean.csv        # Alternative dataset
│
├── src/                               # Source code (35% ML pipeline)
│   ├── preprocess.py                 # Text preprocessing & TF-IDF
│   ├── train.py                      # Model training (LR/NB/SVM)
│   ├── evaluate.py                   # Model evaluation & metrics
│   └── ui_streamlit.py               # Interactive dashboard (20% visualization)
│
├── model/                             # Trained models (generated)
│   ├── label_encoder.joblib
│   ├── vectorizer.joblib
│   └── model-{lr,nb,svm}.joblib
│
├── artifacts/                         # Evaluation outputs (generated)
│   ├── report-*.txt                  # Classification reports
│   ├── cm-*.png                      # Confusion matrices
│   └── roc-*.png                     # ROC curves
│
└── opensepec/                         # OpenSpec docs (25% workflow)
    ├── project.md                    # Project specification
    ├── AGENTS.md                     # Workflow trace
    └── proposals/
        └── 0001-preprocess-module.md # Technical proposals
```

## 📊 ML Pipeline (35%)

### Data Preparation (`src/preprocess.py`)

- Text cleaning: URL, email, punctuation removal
- TF-IDF vectorization with n-grams (1,2)
- Stopword filtering with NLTK

### Training (`src/train.py`)

- **Logistic Regression**: Linear model with L2 regularization
- **Naive Bayes**: Multinomial NB for text classification
- **SVM**: LinearSVC for large-scale classification
- Pipeline architecture with integrated preprocessing
- Automatic model selection by macro F1-score

### Evaluation (`src/evaluate.py`)

- Classification report (precision, recall, F1, support)
- Confusion matrix visualization
- ROC curve analysis (AUC)

## 🎨 Visualization & Interpretability (20%)

Interactive Streamlit dashboard featuring:

1. **Data Overview** - Class distribution bar chart
2. **Token Analysis** - Special token counts (<URL>, <EMAIL>, <PHONE>, <NUM>)
3. **Top Discriminative Tokens** - Most important features per class
4. **ROC Curve** - Model discrimination capability
5. **Precision-Recall Curve** - Trade-off analysis
6. **Confusion Matrix** - Test set performance with custom threshold
7. **Threshold Sweep** - Performance metrics across decision boundaries
8. **Live Inference** - Real-time message classification

### Dashboard Controls

- Dataset selection (supports multiple CSVs)
- Train/test split ratio
- Random seed for reproducibility
- Decision threshold tuning (0.1-0.99)
- Model selection (LR/NB/SVM)

## 📝 OpenSpec Workflow (25%)

### Project Documentation

- **`opensepec/project.md`**: Project objectives, scope, architecture
- **`opensepec/AGENTS.md`**: Complete agent workflow trace
- **`opensepec/proposals/`**: Technical decision documentation

### Development Process

1. Requirement analysis and scope definition
2. Architecture design with OpenSpec standards
3. Iterative implementation with workflow tracking
4. Comprehensive testing and validation
5. Documentation and presentation preparation

## 🔧 Configuration

### Preprocessing

```python
build_vectorizer(
    ngram=(1, 2),      # Unigrams + bigrams
    min_df=2,          # Min document frequency
    max_df=0.95,       # Max document frequency
    stop_words='english'
)
```

### Training

- Test split: 20%
- Random state: 42
- Stratified sampling: Yes
- Cross-validation: Holdout validation

## 📈 Performance Metrics

All models evaluated on:

- **Precision**: Spam prediction accuracy
- **Recall**: Spam detection coverage
- **F1-Score**: Balanced performance metric
- **Confusion Matrix**: Classification breakdown
- **ROC-AUC**: Overall discrimination ability

## 🧪 Testing

Verify installation:

```bash
# Test preprocessing
python -c "from src.preprocess import clean_text; print(clean_text('Visit http://spam.com now!'))"

# Test model loading
python -c "from joblib import load; print(load('model/model-lr.joblib'))"
```

## 📦 Requirements

Core dependencies:

- pandas 2.3.3 - Data manipulation
- scikit-learn 1.6.1 - ML algorithms
- numpy 2.3.4 - Numerical computing
- nltk 3.9.2 - NLP preprocessing
- streamlit 1.42.1 - Interactive dashboard
- matplotlib 3.10.7 - Static plots
- joblib 1.5.2 - Model persistence

See `requirements.txt` for complete list.

## 🎓 Academic Context

This project fulfills the requirements for NTUT Machine Learning course:

- ✅ OpenSpec workflow completeness (25%)
- ✅ ML Pipeline Implementation (35%)
- ✅ Visualization & Interpretability (20%)
- ✅ Documentation & Presentation (20%)

## 🤝 Contributing

Follow OpenSpec workflow:

1. Review `opensepec/project.md` for project scope
2. Check `opensepec/AGENTS.md` for development patterns
3. Create proposals in `opensepec/proposals/` for major changes
4. Update workflow trace in AGENTS.md

## 📄 License

Educational project for NTUT Machine Learning course (2025).

## 🙏 Acknowledgments

- SMS Spam Collection Dataset
- scikit-learn for ML algorithms
- Streamlit for visualization framework
- NLTK for NLP tools

---

**Built with OpenSpec workflow for robust, documented ML development** 🚀
