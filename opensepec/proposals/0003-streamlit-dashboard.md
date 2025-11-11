# Proposal 0003 — Interactive Streamlit Dashboard

## Motivation

Provide an interactive web interface for model evaluation, visualization, and live
spam detection that demonstrates model interpretability and supports threshold tuning.

## Scope

- `src/ui_streamlit.py`: Complete dashboard implementation
- Multiple visualization components (8+ distinct views)
- Live inference with confidence scores
- Interactive parameter controls

## Technical Design

### Dashboard Architecture

```
Sidebar Controls → Data Loading → Model Loading → Visualizations + Live Inference
```

### Core Components

#### 1. Data Overview (Required for 20% viz score)

- **Class Distribution**: Bar chart showing spam vs ham balance
- **Purpose**: Understand dataset composition

#### 2. Token Analysis

- **Special Token Counts**: <URL>, <EMAIL>, <PHONE>, <NUM>
- **Purpose**: Show preprocessing impact

#### 3. Top Discriminative Tokens

- **Per-Class Feature Importance**: Ranked by model coefficients
- **Challenge**: Extract from Pipeline models
- **Solution**: Navigate Pipeline steps to find estimator with coef\_
- **Purpose**: Model interpretability

#### 4. ROC Curve (Required for 20% viz score)

- **FPR vs TPR**: With AUC score
- **Purpose**: Overall discrimination capability

#### 5. Precision-Recall Curve (Required for 20% viz score)

- **Precision vs Recall**: Trade-off visualization
- **Purpose**: Especially relevant for imbalanced data

#### 6. Confusion Matrix (Required for 20% viz score)

- **Test Set Performance**: With custom threshold
- **Metrics Display**: Precision, Recall, F1
- **Purpose**: Detailed classification breakdown

#### 7. Threshold Sweep

- **Interactive Analysis**: Performance across decision thresholds (0.1-0.95)
- **Metrics**: Precision, Recall, F1 at each threshold
- **Purpose**: Optimal threshold selection

#### 8. Live Inference (Required for 20% viz score)

- **Real-time Prediction**: User input → spam/ham classification
- **Confidence Score**: Probability estimate
- **Example Messages**: Pre-filled spam/ham samples
- **Purpose**: Practical demonstration

### Interactive Controls (Sidebar)

```python
Inputs:
- Dataset CSV selector (multi-file support)
- Test size slider (0.1-0.4)
- Random seed (reproducibility)
- Decision threshold slider (0.1-0.99)
- Model directory path
- Model selection (lr/nb/svm)
```

## Acceptance Criteria (AC)

- **AC1**: All 8 visualization components render without errors
- **AC2**: Live inference accepts user input and returns prediction
- **AC3**: Example buttons populate text area correctly
- **AC4**: Threshold slider updates confusion matrix dynamically
- **AC5**: Multiple datasets can be selected and loaded
- **AC6**: Top tokens display non-empty results for coefficient-based models
- **AC7**: Empty message input shows friendly warning (not crash)
- **AC8**: Session state persists across interactions

## Implementation Challenges & Solutions

### Challenge 1: Empty Top Tokens Tables

**Problem**: `extract_top_tokens()` returned empty list for Pipeline models

**Root Cause**: `model.coef_` doesn't exist on Pipeline, only on final estimator

**Solution**:

```python
def extract_top_tokens(model, class_id, vectorizer, top_n=15):
    # Navigate pipeline to find estimator with coef_
    est = model
    if hasattr(model, 'named_steps'):
        for step in model.named_steps.values():
            if hasattr(step, 'coef_'):
                est = step
                break
    # Extract coefficients and map to feature names
    coef = est.coef_[0]
    idx = np.argsort(coef)
    terms = vectorizer.get_feature_names_out()
    return list(zip(terms[idx[:top_n]], coef[idx[:top_n]]))
```

### Challenge 2: Example Button State Management

**Problem**: Clicking example buttons didn't populate text area

**Root Cause**: Streamlit reruns script on interaction, losing local variables

**Solution**: Use `st.session_state` for persistence

```python
if 'msg' not in st.session_state:
    st.session_state['msg'] = ""

if st.button("Use spam example"):
    st.session_state['msg'] = sample_spam

st.text_area("Enter message", key='msg')
```

### Challenge 3: NameError on msg_clean

**Problem**: `NameError: name 'msg_clean' is not defined`

**Root Cause**: Variable used before definition in prediction block

**Solution**: Define `msg_clean` before use and validate input

```python
msg = st.session_state.get('msg', '')
msg_clean = clean_text(msg)
if not msg_clean:
    st.warning("Please enter a non-empty message")
else:
    # Proceed with prediction
```

### Challenge 4: Multi-Dataset Support

**Problem**: Only one CSV hardcoded

**Solution**: Recursive file discovery

```python
dataset_files = []
for root, dirs, files in os.walk('datasets'):
    for fn in files:
        if fn.lower().endswith('.csv'):
            path = os.path.join(root, fn).replace('\\', '/')
            dataset_files.append(path)
```

## Risks & Mitigation

**Risk 1**: Large datasets causing slow reruns

- **Mitigation**: Use `@st.cache_data` for expensive operations
- **Status**: Can be added if performance issues arise

**Risk 2**: Model files not found

- **Mitigation**: Check file existence, show clear error messages
- **Status**: Implemented with friendly error handling

**Risk 3**: Browser compatibility issues

- **Mitigation**: Use standard Streamlit components (well-tested)
- **Status**: No custom JS, pure Python components

## Testing Approach

### Manual Testing Checklist

```
□ All visualizations render
□ Sidebar controls update correctly
□ Example buttons work
□ Live prediction with custom text works
□ Empty input shows warning
□ Dataset switching works
□ Threshold slider updates confusion matrix
□ Model switching works
```

### Validation

```bash
streamlit run src\ui_streamlit.py
# Navigate to http://localhost:8501
# Test each component systematically
```

## Visualization Requirements (20% Score)

Rubric requires:

- ✅ Confusion matrix
- ✅ ROC curve
- ✅ Precision-recall curve
- ✅ Feature importance (top tokens)
- ✅ Data distribution
- ✅ Interactive elements
- ✅ Live prediction

**Exceeded Requirements**: 8 components vs ~4 required

## Impact Analysis

### Dependencies

- `src/preprocess.py` - Text cleaning function
- `model/` directory - Trained models and vectorizer
- `datasets/` directory - CSV files

### User Impact

- Non-technical users can interact with models
- Threshold tuning enables precision/recall trade-offs
- Live inference demonstrates practical value

## Alternatives Considered

### Alternative 1: Flask + React

- **Rejected**: Heavier development, less focus on ML
- **Streamlit advantages**: Rapid development, Python-native

### Alternative 2: Jupyter Notebook

- **Rejected**: Less interactive, harder to deploy
- **Streamlit advantages**: True web app, shareable link

### Alternative 3: CLI-only interface

- **Rejected**: Doesn't meet visualization requirements (20%)
- **Dashboard advantages**: Visual exploration, non-technical accessibility

## Documentation Requirements

- [x] README section on dashboard usage
- [x] Inline comments for complex logic
- [x] Function docstrings
- [x] Dashboard controls explanation

## Timeline

- **Proposal**: Day 2 (Week 2)
- **Initial Implementation**: Day 2-3 (Week 2)
- **Bug Fixes**: Day 4-5 (Week 2)
- **Polish**: Day 1 (Week 3)
- **Testing**: Day 1-2 (Week 3)

## Status

✅ **Implemented** - All acceptance criteria met

- 8 visualization components working
- Live inference with session state
- Multi-dataset support
- Top tokens extraction from pipelines
- Comprehensive error handling
- Interactive threshold control

## Future Enhancements

- [ ] Model comparison view (side-by-side)
- [ ] Batch prediction from uploaded CSV
- [ ] Export predictions to file
- [ ] A/B testing framework
- [ ] Performance caching with `@st.cache_data`
