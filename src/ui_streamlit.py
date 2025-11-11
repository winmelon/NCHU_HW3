import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from joblib import load
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    auc, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
)

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Spam/Ham Dashboard",
    page_icon="📧",
    layout="wide"
)

st.title("📧 Spam/Ham Classifier — Phase 4 Visualizations")
st.write("Interactive dashboard for data distribution, token patterns, model performance, and live inference")

# ------------- Utils ----------------
def load_csv(path):
    # Try reading with header first (most cleaned CSVs include headers). If that
    # doesn't yield recognizable label/text columns, fall back to header=None.
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception:
        df = pd.read_csv(path, encoding="utf-8", header=None)
        if df.shape[1] == 2:
            df.columns = ["label", "text"]
        return df

    # Normalize column names for easier downstream handling
    cols_lower = [str(c).lower() for c in df.columns]
    if df.shape[1] == 2:
        # If columns already indicate label/text, rename if necessary
        if 'label' in cols_lower and 'text' in cols_lower:
            return df
        # try to detect which column is label / text
        label_idx = None
        text_idx = None
        for i, c in enumerate(cols_lower):
            if any(k in c for k in ['label', 'class', 'category']):
                label_idx = i
            if any(k in c for k in ['text', 'message', 'sms', 'content']):
                text_idx = i
        if label_idx is not None and text_idx is not None:
            df = df.rename(columns={df.columns[label_idx]: 'label', df.columns[text_idx]: 'text'})
            return df
        # fallback: assume the two columns are label/text
        df.columns = ['label', 'text']
        return df

    # If header read but didn't contain label/text, try headerless CSV
    try:
        df_noheader = pd.read_csv(path, encoding='utf-8', header=None)
        if df_noheader.shape[1] == 2:
            df_noheader.columns = ['label', 'text']
            return df_noheader
    except Exception:
        pass

    return df

def clean_text(s):
    if not isinstance(s,str): return ""
    s = s.lower()
    s = re.sub(r"http\S+","<URL>",s)
    s = re.sub(r"\S+@\S+","<EMAIL>",s)
    s = re.sub(r"\d{10,}","<PHONE>",s)
    s = re.sub(r"\d+","<NUM>",s)
    return s

def extract_top_tokens(model, class_id, vectorizer, top_n=15):
    """
    Extract top tokens for a class from a model that may be a raw estimator or a Pipeline.
    Returns list of (term, coef) tuples. If coefficients aren't available, returns empty list.
    """
    est = model
    # If model is a pipeline, try to find the final estimator that has coef_
    try:
        # sklearn Pipeline exposes named_steps or steps
        if hasattr(model, 'named_steps'):
            for name, step in model.named_steps.items():
                if hasattr(step, 'coef_'):
                    est = step
                    break
        elif hasattr(model, 'steps'):
            for name, step in model.steps:
                if hasattr(step, 'coef_'):
                    est = step
                    break
    except Exception:
        # fallback to original model
        est = model

    if not hasattr(est, 'coef_'):
        return []

    coef = est.coef_[0]
    idx = np.argsort(coef)
    if class_id == 0:
        sel = idx[:top_n]
    else:
        sel = idx[-top_n:][::-1]

    # get feature names from provided vectorizer if possible
    try:
        terms = np.array(vectorizer.get_feature_names_out())
    except Exception:
        # fallback: if pipeline contains a vectorizer, try to access it
        terms = None
        try:
            if hasattr(model, 'named_steps'):
                for step in model.named_steps.values():
                    if hasattr(step, 'get_feature_names_out'):
                        terms = np.array(step.get_feature_names_out())
                        break
        except Exception:
            terms = None

    if terms is None:
        terms = np.array([f"f{i}" for i in range(len(coef))])

    return list(zip(terms[sel], coef[sel]))

# ------------- Sidebar Controls ----------------
st.sidebar.header("Inputs")

# list CSV files under datasets/ (include subfolders like datasets/origin)
dataset_files = []
for root, dirs, files in os.walk('datasets'):
    for fn in files:
        if fn.lower().endswith('.csv'):
            path = os.path.join(root, fn).replace('\\', '/')
            dataset_files.append(path)

# prefer cleaned file if present
dataset_files = sorted(dataset_files, key=lambda p: (0 if 'clean' in p.lower() else 1, p))
dataset_file = st.sidebar.selectbox('Dataset CSV', dataset_files)

test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.25, 0.01)
seed = st.sidebar.number_input("Seed", 1, 9999, 42)
threshold = st.sidebar.slider("Decision threshold", 0.1, 0.99, 0.5, 0.01)

model_dir = st.sidebar.text_input("Models dir", "model")
models = [f for f in os.listdir(model_dir) if f.startswith("model-")]
model_name = st.sidebar.selectbox("Model", models)

# ---------------- Load Data ----------------
df = load_csv(dataset_file)

# 自動找 label 欄 & text 欄
possible_label_cols = ["label","Category","class","col_0"]
possible_text_cols  = ["text","Message","sms","content","col_1"]

label_col = None
text_col = None

for c in df.columns:
    col_name = str(c).lower()   # ✅ 確保為 string
    if any(k.lower() in col_name for k in possible_label_cols):
        label_col = c
    if any(k.lower() in col_name for k in possible_text_cols):
        text_col = c

# fallback → 若兩欄資料，視為 label/text
if label_col is None or text_col is None:
    if df.shape[1] == 2:
        df.columns = ["label","text"]
        label_col = "label"
        text_col = "text"
    else:
        st.error(f"⚠️ 找不到資料欄位，請檢查 CSV header\n\ncolumns = {list(df.columns)}")
        st.stop()

# rename 統一欄位
df = df[[label_col, text_col]].rename(columns={label_col:"label", text_col:"text"})

# clean text
df["clean"] = df["text"].astype(str).apply(clean_text)

# encode labels
labels = sorted(df["label"].unique())
label_to_id = {l:i for i,l in enumerate(labels)}
df["y"] = df["label"].map(label_to_id)

# ---------------- Train/Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["y"], test_size=test_size, random_state=seed, stratify=df["y"]
)

# load model + vectorizer
model = load(os.path.join(model_dir, model_name))
vectorizer = load(os.path.join(model_dir, "vectorizer.joblib"))

# X_train_vec = vectorizer.transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# ---------------- Predictions ----------------
# pipeline will vectorize itself
if hasattr(model, "predict_proba"):
    prob = model.predict_proba(X_test)[:, 1]
else:
    score = model.decision_function(X_test)
    prob = 1/(1+np.exp(-score))
pred_custom = (prob > threshold).astype(int)

# ---------------- Metrics ----------------
cm = confusion_matrix(y_test, pred_custom)
prec = precision_score(y_test, pred_custom, zero_division=0)
rec = recall_score(y_test, pred_custom, zero_division=0)
f1 = f1_score(y_test, pred_custom, zero_division=0)

# ---------------- Layout ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Data Overview — Class Distribution")
    st.bar_chart(df["label"].value_counts())

with col2:
    st.subheader("Token Replacement Counts")
    token_counts = pd.Series({
        "<URL>": df["clean"].str.contains("<URL>").sum(),
        "<EMAIL>": df["clean"].str.contains("<EMAIL>").sum(),
        "<PHONE>": df["clean"].str.contains("<PHONE>").sum(),
        "<NUM>": df["clean"].str.contains("<NUM>").sum(),
    })
    st.table(token_counts.rename("count"))

# ---------------- Top Tokens by class ----------------
st.subheader("Top Tokens by Class")

top_n = st.slider("Top-N tokens", 5, 30, 15)
colA, colB = st.columns(2)

tokens_ham = extract_top_tokens(model, 0, vectorizer, top_n)
tokens_spam = extract_top_tokens(model, 1, vectorizer, top_n)

with colA:
    st.write("#### Class: ham")
    st.table(tokens_ham)

with colB:
    st.write("#### Class: spam")
    st.table(tokens_spam)

# ---------------- ROC & PR curves ----------------
fpr, tpr, _ = roc_curve(y_test, prob)
prec_curve, rec_curve, _ = precision_recall_curve(y_test, prob)

col3, col4 = st.columns(2)
with col3:
    st.subheader("ROC")
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr)
    ax.plot([0,1],[0,1],"--")
    st.pyplot(fig)

with col4:
    st.subheader("Precision-Recall")
    fig, ax = plt.subplots()
    ax.plot(rec_curve, prec_curve)
    st.pyplot(fig)

# ---------------- Model performance (test) ----------------
st.subheader("Model Performance (Test)")
col_perf1, col_perf2 = st.columns([1,1])
with col_perf1:
    st.write("#### Confusion matrix")
    fig_cm, ax_cm = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax_cm, values_format='d')
    ax_cm.set_title("Confusion Matrix")
    st.pyplot(fig_cm)
with col_perf2:
    st.write("#### Metrics")
    st.metric("Precision", f"{prec:.3f}")
    st.metric("Recall", f"{rec:.3f}")
    st.metric("F1", f"{f1:.3f}")

# ---------------- Threshold sweep ----------------
st.subheader("Threshold sweep (precision / recall / f1)")
ths = np.arange(0.1,0.95,0.05)
rows=[]
for t in ths:
    pc = (prob>t).astype(int)
    rows.append([t,
        precision_score(y_test, pc, zero_division=0),
        recall_score(y_test, pc, zero_division=0),
        f1_score(y_test, pc, zero_division=0)
    ])
st.dataframe(pd.DataFrame(rows, columns=["threshold","precision","recall","f1"]))

# ---------------- Live Inference ----------------
st.subheader("Live Inference")

sample_spam = "WINNER! You have won a free ticket. Call now."
sample_ham = "Hi John, are we meeting tomorrow?"

# Use session state so example buttons persist into the text area across reruns
if 'msg' not in st.session_state:
    st.session_state['msg'] = ""

col5, col6 = st.columns(2)
with col5:
    if st.button("Use spam example"):
        st.session_state['msg'] = sample_spam
with col6:
    if st.button("Use ham example"):
        st.session_state['msg'] = sample_ham

# text_area is bound to session_state['msg'] so it keeps value across interactions
st.text_area("Enter a message to classify", key='msg')

if st.button("Predict"):
    # read from session state (reflects typed or prefilled value)
    msg = st.session_state.get('msg', '')
    msg_clean = clean_text(msg)
    if not msg_clean:
        st.warning("Please enter a non-empty message to classify.")
    else:
        # ✅ 直接丟 pipeline (pipeline may vectorize internally)
        if hasattr(model, "predict_proba"):
            p = model.predict_proba([msg_clean])[0][1]
        else:
            p = 1/(1+np.exp(-model.decision_function([msg_clean])))[0]

        pred = "spam" if p>threshold else "ham"
        st.success(f"Prediction: **{pred}**  | confidence={p:.4f}")
