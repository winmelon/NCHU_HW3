# Proposal 0002 — Training Pipeline Architecture

## Motivation

Establish a robust training pipeline that supports multiple classification algorithms
and ensures reproducible results through consistent preprocessing and model persistence.

## Scope

- `src/train.py`: Main training orchestration
- Model algorithms: Logistic Regression, Naive Bayes, LinearSVM
- Pipeline integration: TF-IDF vectorization + classification
- Model persistence: Save trained models, vectorizer, and label encoder

## Technical Design

### Architecture

```
Data Loading → Label Encoding → Train/Test Split → TF-IDF Pipeline → Model Training → Persistence
```

### Pipeline Components

1. **Data Loading**: `load_dataset()` with automatic column detection
2. **Label Encoding**: Convert text labels (spam/ham) to numeric (0/1)
3. **Splitting**: 80/20 train-test with stratification (random_state=42)
4. **Pipeline**: `TfidfVectorizer → Classifier` as single unit
5. **Training**: Fit pipeline on training data
6. **Persistence**: Save with joblib for reproducibility

### Model Selection

- **Logistic Regression**: Fast, interpretable, coefficients for feature importance
- **Naive Bayes**: Proven effectiveness on text, natural probability estimates
- **LinearSVM**: Robust to high-dimensional data, good generalization

### Why Pipeline?

- Prevents data leakage (vectorizer fitted only on train data)
- Simplifies inference (single object for transform + predict)
- Ensures consistency between training and deployment

## Acceptance Criteria (AC)

- **AC1**: Train all three models (LR, NB, SVM) successfully
- **AC2**: Save models to `model/model-{algo}.joblib`
- **AC3**: Save fitted vectorizer to `model/vectorizer.joblib` (only once)
- **AC4**: Save label encoder to `model/label_encoder.joblib`
- **AC5**: Display classification report for each model on validation set
- **AC6**: Identify and report best model by macro F1-score
- **AC7**: Reproducible results with random_state=42

## Implementation Details

### File Outputs

```
model/
├── label_encoder.joblib      # Label encoder (ham/spam → 0/1)
├── vectorizer.joblib          # Fitted TF-IDF vectorizer
├── model-lr.joblib           # Logistic Regression pipeline
├── model-nb.joblib           # Naive Bayes pipeline
└── model-svm.joblib          # SVM pipeline
```

### Configuration

```python
ALGOS = {
    "lr": LogisticRegression(max_iter=1000, n_jobs=None),
    "nb": MultinomialNB(),
    "svm": LinearSVC()
}
```

## Risks & Mitigation

**Risk 1**: SVM lacks `predict_proba()`

- **Mitigation**: Use `decision_function()` and normalize to probability in UI

**Risk 2**: Imbalanced dataset affecting performance

- **Mitigation**: Use stratified split, report per-class metrics

**Risk 3**: TF-IDF vocabulary size causing memory issues

- **Mitigation**: Set `max_df=0.95, min_df=2` to filter extreme frequencies

## Testing Approach

### Unit Testing

```bash
# Test dataset loading
python -c "from src.train import load_dataset; df = load_dataset('datasets/sms_spam_no_header.csv'); print(df.shape)"

# Test model persistence
python -c "from joblib import load; model = load('model/model-lr.joblib'); print(model)"
```

### Integration Testing

```bash
# Full training run
python src\train.py
# Expected: 3 models saved, performance comparison printed
```

### Validation Criteria

- F1-score (macro avg) >= 0.90 for at least one model
- All models complete training without errors
- Saved models can be loaded and used for prediction

## Impact Analysis

### Upstream Dependencies

- `src/preprocess.py` (Proposal 0001) - Must be implemented first

### Downstream Dependencies

- `src/evaluate.py` - Will load these trained models
- `src/ui_streamlit.py` - Will use for inference

### Breaking Changes

- None (new module)

## Alternatives Considered

### Alternative 1: Separate vectorization and training

- **Rejected**: Increases risk of train-test leakage
- **Pipeline approach**: Guarantees consistency

### Alternative 2: GridSearchCV for hyperparameter tuning

- **Deferred**: Adds complexity, baseline models sufficient for first iteration
- **Future enhancement**: Can add if baseline performance insufficient

### Alternative 3: Deep learning models (LSTM, BERT)

- **Out of scope**: Project focused on traditional ML for interpretability
- **Traditional ML advantages**: Faster training, smaller models, explainable features

## Documentation Requirements

- [x] Docstring for `load_dataset()` with args and return type
- [x] Docstring for `main()` explaining pipeline flow
- [x] Inline comments for non-obvious logic
- [x] README section on training usage

## Timeline

- **Proposal**: Day 1 (Week 1)
- **Implementation**: Day 1-2 (Week 1)
- **Testing**: Day 2 (Week 1)
- **Documentation**: Day 2 (Week 1)

## Status

✅ **Implemented** - All acceptance criteria met

- Training pipeline working with 3 models
- Model persistence functional
- Best model selection by macro F1
- Comprehensive docstrings added
