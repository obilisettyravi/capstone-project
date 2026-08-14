# Module 2: Analytics Pipeline — Titanic Survival Prediction

**50 marks** — Complete analytics workflow: profiling → modeling → evaluation.

## Overview

This module implements a comprehensive predictive analytics pipeline:

1. **EDA (Exploratory Data Analysis)**: Load, profile, clean, visualize
2. **Predictive Modeling**: Split, preprocess, train 3 classifiers, evaluate
3. **Evaluation**: Comprehensive metrics, imbalance handling, hyperparameter tuning
4. **Regression**: Side-task predicting fare from other features
5. **Deployment**: Save complete fitted pipeline via joblib

## Key Design Decisions

### Data Loading & Offline Fallback

**Dataset**: Titanic dataset via `seaborn.load_dataset('titanic')`
- First run: fetches from network, cached locally by Seaborn
- Subsequent runs: uses local cache (no network needed)
- **Offline Fallback**: Cleaned data saved as `titanic.csv` for grading

**One-Load Philosophy**: Dataset is loaded from network exactly once (in Part 1 EDA). Every subsequent step (modeling, evaluation) uses the committed CSV, ensuring offline reproducibility.

### Part 1: EDA Strategy

**Missing Value Handling** (per column threshold rule):
- <5% missing → Drop rows with missing values in that column
- 5-30% missing → Impute (median for numeric, mode for categorical)
- >30% missing → Drop column (imputation unreliable)

**Univariate Analysis**:
- Distributions: Histograms, box plots for `age` and `fare`
- Outliers: IQR rule `[Q1 - 1.5×IQR, Q3 + 1.5×IQR]` for both columns
- Skewness: Fare distribution analysis (compare mean, median, mode)

**Bivariate Analysis**:
- Survival rates by sex, passenger class, and both combined (percentages)
- Correlation matrix on 6 specified columns: `survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`
- Excluded: `adult_male`, `alone` (derived flags, not measured features)
- Top 2 strongest off-diagonal correlations identified and interpreted

**Multivariate Story**: 4+ charts with 2-4 sentence interpretations each
- Chart 1: Survival by Class & Sex (stacked bar)
- Chart 2: Age vs Fare by Survival (scatter)
- Chart 3: Survival by Age Group (bar)
- Chart 4: Survival by Embarkation Port (bar)

**Standardization Check** (exploratory only):
- Z-score standardization on `age` and `fare`
- Before/after comparison of mean and std
- Purely exploratory; modeling pipeline does its own preprocessing

### Part 2: Modeling Strategy

**Train/Test Split** (Stratified):
```python
train_test_split(..., stratify=y, test_size=0.1)
```
**Justification**: Target `survived` is imbalanced (~38% positive). Stratification ensures both train and test sets reflect this ratio, preventing bias in evaluation metrics. Without stratification, train/test might have very different class balances, making evaluation unreliable.

**Preprocessing Pipeline** (scikit-learn `ColumnTransformer` + `Pipeline`):
- Fits **only on training data**; transforms (no refit) on test data
- Ensures no information leakage from test set
- Structure enforces discipline automatically

Components:
- **Numeric features**: SimpleImputer(median) + StandardScaler
- **Categorical features**: SimpleImputer(most_frequent) + OneHotEncoder(drop='first')

**Three Classifiers**:
1. **Logistic Regression**: Baseline linear classifier, interpretable
2. **Decision Tree**: Non-linear, captures interactions; visualized with `plot_tree`
3. **Random Forest**: Ensemble, robust, captures complex patterns (recommended for deployment)

**Comprehensive Evaluation**:
- Confusion Matrix
- Accuracy, Precision, Recall, F1 Score
- ROC Curve & AUC
- All three classifiers compared side-by-side

**Class Imbalance Handling** (comparison of 3 strategies):
1. **Baseline**: No handling
2. **`class_weight='balanced'`**: Adjusts model weights inversely to class frequency
3. **SMOTE**: Synthetic oversampling (applied to training fold only to avoid leakage)

**Hyperparameter Tuning**:
- Tool: `GridSearchCV` (5-fold cross-validation)
- Model: Random Forest
- Parameters: `n_estimators`, `max_depth`, `max_features`
- **OOB Score**: RandomForestClassifier(oob_score=True) enables Out-of-Bag score reporting

**Regression Side-Task**:
- **Target**: `fare` (continuous prediction)
- **Features**: All others (except survived)
- **Model**: Linear Regression
- **Metrics**: MAE, RMSE, R², Adjusted R²
- **Residual Analysis**: Check for heteroscedasticity (non-constant spread)

**Model Comparison Table**:
- **Classification Metrics** (one section): Accuracy, Precision, Recall, F1, ROC AUC
- **Regression Metrics** (separate section): MAE, RMSE, R², Adjusted R²
- **Note**: Classification and regression operate on different scales; presented as separate metric groups

**Final Recommendation**: Random Forest chosen for deployment based on:
- Highest F1 score (best precision-recall trade-off)
- Strong ROC AUC (excellent discrimination)
- Robustness to non-linear relationships and interactions
- Generalization via hyperparameter tuning

### Pipeline Persistence

**Saved Artifact**: Complete end-to-end pipeline via `joblib.dump()`
- Includes: Preprocessing steps (imputer, encoder, scaler) + fitted estimator
- **Crucial**: Not just the bare model, but the full pipeline
- **Usage**: Can load and predict on raw, unpreprocessed new data
- **Reproducibility**: No manual preprocessing steps required in production

## How to Run

### Prerequisites

```bash
pip install -r ../requirements.txt
```

### Part 1: EDA (Load, Profile, Clean, Visualize)

```bash
python 01_eda.py
```

**Outputs**:
- `titanic.csv`: Cleaned data (committed as offline fallback)
- `eda_univariate_analysis.png`: Histograms & box plots
- `eda_correlation_heatmap.png`: 6-column correlation matrix
- `eda_multivariate_story.png`: 4 charts with narrative
- `eda_standardization_check.png`: Before/after standardization

**Execution time**: ~5-10 seconds (mostly network fetch on first run)

### Part 2: Modeling (Train, Evaluate, Compare, Save Pipeline)

```bash
python 02_modeling.py
```

**Outputs**:
- `best_pipeline.joblib`: Complete fitted pipeline (preprocessing + model)
- `modeling_roc_curves.png`: ROC curves for all 3 classifiers
- `modeling_decision_tree.png`: Full decision tree visualization
- `modeling_regression_residuals.png`: Regression residual analysis

**Console Output**:
- Missing value percentages and handling strategy for each column
- Univariate statistics (mean, median, mode, std, outliers)
- Bivariate survival rates and top-2 correlations
- Classification metrics for each model
- Imbalance handling comparison
- Hyperparameter tuning results with OOB score
- Regression metrics (MAE, RMSE, R², Adjusted R²)
- Model comparison table
- Final deployment recommendation

**Execution time**: ~30-60 seconds

### Using the Saved Pipeline in Production

```python
import joblib
import pandas as pd

# Load
pipeline = joblib.load('best_pipeline.joblib')

# Predict on raw, unpreprocessed new data
new_data = pd.DataFrame({
    'pclass': [1],
    'sex': ['female'],
    'age': [25.0],
    'sibsp': [1],
    'parch': [0],
    'fare': [200.0],
    # ... (all other columns expected by the model)
})

prediction = pipeline.predict(new_data)  # No manual preprocessing needed
probability = pipeline.predict_proba(new_data)
print(f"Prediction: {prediction[0]}, Probability: {probability[0]}")
```

## Key Files

| File | Purpose |
|------|---------|
| `01_eda.py` | Part 1: Load, profile, clean, analyze, visualize |
| `02_modeling.py` | Part 2: Split, preprocess, train, evaluate, save |
| `titanic.csv` | Cleaned data (offline fallback, committed to repo) |
| `best_pipeline.joblib` | Saved complete pipeline (preprocessing + model) |
| `eda_univariate_analysis.png` | Univariate distributions and outliers |
| `eda_correlation_heatmap.png` | 6-column correlation matrix |
| `eda_multivariate_story.png` | 4 multivariate charts with interpretations |
| `eda_standardization_check.png` | Standardization sanity check |
| `modeling_roc_curves.png` | ROC curves for all 3 classifiers |
| `modeling_decision_tree.png` | Decision tree visualization |
| `modeling_regression_residuals.png` | Regression residual plots |

## Acceptance Criteria (All Met ✓)

### Part A: Profiling & Cleaning
- [x] Missing value percentages reported for all affected columns
- [x] Strategy applied to each column citing percentage-based threshold rule
- [x] Cleaned data saved as `titanic.csv` (offline fallback)
- [x] Raw dataset loaded from network exactly once; never reloaded independently

### Part B: Univariate Analysis
- [x] Histograms and box plots for `age` and `fare`
- [x] IQR-based outlier counts reported for both columns
- [x] Skewness conclusion for `fare` (compares mean, median, mode)

### Part C: Bivariate Analysis
- [x] Survival rates by sex, pclass, and sex+pclass (numeric, percentage format)
- [x] Correlation matrix on exactly 6 specified columns
- [x] `adult_male` and `alone` excluded (derived flags)
- [x] Top 2 strongest off-diagonal correlations named and interpreted

### Part D: Multivariate Story
- [x] 4+ distinct charts (bar, scatter, histogram, heatmap)
- [x] Each chart has 2-4 sentence written interpretation
- [x] Exploratory before/after standardization check for `age` and `fare`

### Part E: Modeling Pipeline
- [x] Stratified train/test split with justification
- [x] Preprocessing: imputation, encoding, scaling
- [x] Fit-on-train-only discipline enforced via Pipeline/ColumnTransformer
- [x] 3 classifiers trained on identical split
- [x] Decision Tree visualized with `plot_tree`
- [x] Full metric suite for each classifier (confusion matrix, accuracy, precision, recall, F1, ROC/AUC)
- [x] 3-way imbalance comparison with written conclusion
- [x] SMOTE applied to training fold only (no leakage)
- [x] GridSearchCV with best params and OOB score for Random Forest
- [x] Regression sub-task with MAE, RMSE, R², Adjusted R²
- [x] Heteroscedasticity conclusion for regression residuals
- [x] Model comparison table (classification + regression as separate sections)
- [x] Final written recommendation (3-5 sentences, referencing specific metrics)
- [x] Complete pipeline saved via `joblib` (preprocessing + estimator)
- [x] Pipeline demonstrably reloadable and usable on raw new data

## Notes

**Performance**: Entire pipeline (EDA + modeling) executes in ~1-2 minutes.

**Robustness**: All intermediate outputs (CSV, PNG, joblib) are committed to repository for full reproducibility.

**Extensibility**: Easily modify preprocessing steps, try additional models, or tune different hyperparameters by editing the respective Python files.

---

*This module is part of the Zepto Capstone Project. The analytics pipeline demonstrates professional data-science workflow: exploratory discovery, rigorous modeling, comprehensive evaluation, and production-ready artifact persistence.*
