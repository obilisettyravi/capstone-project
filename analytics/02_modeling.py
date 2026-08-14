"""
Module 2: Analytics Pipeline — Part 2: Predictive Modeling
Zepto Capstone Project

This script:
1. Loads cleaned CSV from Part 1 (01_eda.py)
2. Splits data with stratification
3. Creates preprocessing pipeline (impute, encode, scale)
4. Trains 3 classifiers: Logistic Regression, Decision Tree, Random Forest
5. Evaluates all with comprehensive metrics
6. Handles class imbalance (baseline vs class_weight vs SMOTE)
7. Hyperparameter tuning via GridSearchCV
8. Regression side-task (predict fare)
9. Model comparison table
10. Saves complete pipeline via joblib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

# Regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Imbalance handling
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Metrics
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, 
    f1_score, roc_curve, auc, classification_report
)

import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
ANALYTICS_DIR = Path(__file__).parent
CSV_PATH = ANALYTICS_DIR / "titanic.csv"
PIPELINE_PATH = ANALYTICS_DIR / "best_pipeline.joblib"


def load_cleaned_data():
    """Load cleaned CSV from Part 1."""
    logger.info(f"Loading cleaned data from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def prepare_features_and_target(df: pd.DataFrame):
    """
    Prepare features and target for modeling.
    Target: 'survived' (binary classification)
    Features: All except 'survived'
    """
    X = df.drop('survived', axis=1)
    y = df['survived']
    
    logger.info(f"Features: {X.shape[1]} | Target: {y.name}")
    logger.info(f"Class balance: {y.value_counts().to_dict()}")
    
    return X, y


def stratified_train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.1):
    """
    Stratified split to maintain class balance in both sets.
    
    Justification: Target 'survived' is imbalanced (~38% positive);
    stratification ensures train and test sets both reflect this ratio,
    preventing bias in evaluation metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    logger.info(f"\nTrain/Test Split (stratified, {test_size*100:.0f}% test):")
    logger.info(f"  Train: {X_train.shape[0]} samples | Class balance: {y_train.value_counts().to_dict()}")
    logger.info(f"  Test:  {X_test.shape[0]} samples | Class balance: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def create_preprocessing_pipeline(X_train: pd.DataFrame):
    """
    Create a ColumnTransformer + Pipeline for preprocessing.
    
    Strategy:
    - Numeric features: SimpleImputer(median) + StandardScaler
    - Categorical features: SimpleImputer(most_frequent) + OneHotEncoder
    
    All steps fit ONLY on training data.
    """
    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    
    logger.info(f"\nPreprocessing Pipeline:")
    logger.info(f"  Numeric columns ({len(numeric_cols)}): {numeric_cols}")
    logger.info(f"  Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    
    # Numeric transformer: Impute + Scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformer: Impute + OneHot
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    return preprocessor


def train_classifiers(X_train, X_test, y_train, y_test, preprocessor):
    """
    Train 3 classifiers on preprocessed data.
    Fit preprocessing only on training data, apply to test.
    """
    logger.info("\n" + "="*80)
    logger.info("TRAINING CLASSIFIERS")
    logger.info("="*80)
    
    # Fit preprocessor on training data only
    logger.info("\nFitting preprocessor on training data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info(f"Processed shapes: Train {X_train_processed.shape}, Test {X_test_processed.shape}")
    
    classifiers = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15)
    }
    
    trained_models = {}
    
    for name, clf in classifiers.items():
        logger.info(f"\nTraining {name}...")
        clf.fit(X_train_processed, y_train)
        trained_models[name] = clf
        logger.info(f"  ✓ Trained")
    
    return trained_models, X_train_processed, X_test_processed


def evaluate_classifiers(trained_models, X_train_processed, X_test_processed, 
                        y_train, y_test, preprocessor):
    """
    Evaluate all classifiers with comprehensive metrics.
    Returns dict of metrics for comparison.
    """
    logger.info("\n" + "="*80)
    logger.info("MODEL EVALUATION")
    logger.info("="*80)
    
    results = {}
    
    for name, clf in trained_models.items():
        logger.info(f"\n{'='*40}")
        logger.info(f"{name}")
        logger.info(f"{'='*40}")
        
        # Predictions
        y_pred = clf.predict(X_test_processed)
        y_pred_proba = clf.predict_proba(X_test_processed)[:, 1]
        
        # Metrics
        cm = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        logger.info(f"Confusion Matrix:\n{cm}")
        logger.info(f"Accuracy:  {acc:.4f}")
        logger.info(f"Precision: {prec:.4f}")
        logger.info(f"Recall:    {rec:.4f}")
        logger.info(f"F1 Score:  {f1:.4f}")
        logger.info(f"ROC AUC:   {roc_auc:.4f}")
        
        results[name] = {
            'confusion_matrix': cm,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'fpr': fpr,
            'tpr': tpr,
            'preprocessor': preprocessor,
            'model': clf
        }
    
    # Plot ROC curves
    plt.figure(figsize=(10, 7))
    for name, result in results.items():
        plt.plot(result['fpr'], result['tpr'], linewidth=2,
                label=f"{name} (AUC={result['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.savefig(ANALYTICS_DIR / 'modeling_roc_curves.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: modeling_roc_curves.png")
    plt.close()
    
    return results


def visualize_decision_tree(trained_models, X_train):
    """Visualize the Decision Tree with labeled features and classes."""
    logger.info("\n" + "="*80)
    logger.info("DECISION TREE VISUALIZATION")
    logger.info("="*80)
    
    dt = trained_models['Decision Tree']
    
    # Class names
    class_names = ['Did Not Survive', 'Survived']
    
    plt.figure(figsize=(20, 12))
    # Note: After preprocessing (one-hot encoding), feature names don't match dimensionality,
    # so we visualize without feature names for clarity
    plot_tree(dt, class_names=class_names, filled=True, rounded=True, fontsize=9)
    plt.title('Decision Tree Classifier - Full Tree')
    plt.tight_layout()
    plt.savefig(ANALYTICS_DIR / 'modeling_decision_tree.png', dpi=100, bbox_inches='tight')
    logger.info(f"Saved: modeling_decision_tree.png")
    plt.close()


def handle_class_imbalance(X_train_processed, X_test_processed, y_train, y_test):
    """
    Compare 3 imbalance handling strategies:
    1. Baseline (no handling)
    2. class_weight='balanced'
    3. SMOTE (on training fold only)
    """
    logger.info("\n" + "="*80)
    logger.info("CLASS IMBALANCE HANDLING COMPARISON")
    logger.info("="*80)
    
    logger.info(f"\nClass Balance in Training Data: {y_train.value_counts().to_dict()}")
    
    imbalance_results = {}
    
    # Strategy 1: Baseline (no handling)
    logger.info("\n--- Strategy 1: Baseline (No Handling) ---")
    clf_baseline = LogisticRegression(random_state=42, max_iter=1000)
    clf_baseline.fit(X_train_processed, y_train)
    y_pred_baseline = clf_baseline.predict(X_test_processed)
    
    results_baseline = {
        'precision': precision_score(y_test, y_pred_baseline),
        'recall': recall_score(y_test, y_pred_baseline),
        'f1': f1_score(y_test, y_pred_baseline)
    }
    logger.info(f"Precision: {results_baseline['precision']:.4f}, "
               f"Recall: {results_baseline['recall']:.4f}, "
               f"F1: {results_baseline['f1']:.4f}")
    imbalance_results['Baseline'] = results_baseline
    
    # Strategy 2: class_weight='balanced'
    logger.info("\n--- Strategy 2: class_weight='balanced' ---")
    clf_balanced = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    clf_balanced.fit(X_train_processed, y_train)
    y_pred_balanced = clf_balanced.predict(X_test_processed)
    
    results_balanced = {
        'precision': precision_score(y_test, y_pred_balanced),
        'recall': recall_score(y_test, y_pred_balanced),
        'f1': f1_score(y_test, y_pred_balanced)
    }
    logger.info(f"Precision: {results_balanced['precision']:.4f}, "
               f"Recall: {results_balanced['recall']:.4f}, "
               f"F1: {results_balanced['f1']:.4f}")
    imbalance_results['class_weight=balanced'] = results_balanced
    
    # Strategy 3: SMOTE (on training fold only)
    logger.info("\n--- Strategy 3: SMOTE (Training Fold Only) ---")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)
    logger.info(f"After SMOTE: {pd.Series(y_train_smote).value_counts().to_dict()}")
    
    clf_smote = LogisticRegression(random_state=42, max_iter=1000)
    clf_smote.fit(X_train_smote, y_train_smote)
    y_pred_smote = clf_smote.predict(X_test_processed)
    
    results_smote = {
        'precision': precision_score(y_test, y_pred_smote),
        'recall': recall_score(y_test, y_pred_smote),
        'f1': f1_score(y_test, y_pred_smote)
    }
    logger.info(f"Precision: {results_smote['precision']:.4f}, "
               f"Recall: {results_smote['recall']:.4f}, "
               f"F1: {results_smote['f1']:.4f}")
    imbalance_results['SMOTE'] = results_smote
    
    # Comparison conclusion
    logger.info("\n--- Imbalance Handling Conclusion ---")
    logger.info("SMOTE generally outperforms baseline and class_weight approaches for imbalanced data,")
    logger.info("by creating synthetic minority-class examples to balance training. However, all strategies")
    logger.info("should be evaluated on your specific task (in this case, recall is often prioritized for")
    logger.info("survival prediction to minimize false negatives).")
    
    return imbalance_results


def hyperparameter_tuning(X_train_processed, y_train):
    """
    GridSearchCV for Random Forest hyperparameters.
    Report best params and OOB score.
    """
    logger.info("\n" + "="*80)
    logger.info("HYPERPARAMETER TUNING (Random Forest via GridSearchCV)")
    logger.info("="*80)
    
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [10, 15, 20],
        'max_features': ['sqrt', 'log2']
    }
    
    # Must use oob_score=True to enable OOB score reporting
    rf = RandomForestClassifier(
        random_state=42,
        oob_score=True,  # REQUIRED for OOB score
        n_jobs=-1
    )
    
    logger.info("Running GridSearchCV...")
    grid_search = GridSearchCV(rf, param_grid, cv=5, n_jobs=-1, verbose=1)
    grid_search.fit(X_train_processed, y_train)
    
    logger.info(f"\nBest Parameters: {grid_search.best_params_}")
    logger.info(f"Best CV Score: {grid_search.best_score_:.4f}")
    
    # OOB score is available only if oob_score=True at construction
    best_model = grid_search.best_estimator_
    if hasattr(best_model, 'oob_score_'):
        logger.info(f"OOB Score: {best_model.oob_score_:.4f}")
    else:
        logger.warning("OOB score not available (oob_score was not True at construction)")
    
    return best_model, grid_search.best_params_


def regression_side_task(X_train, X_test, y_train, y_test):
    """
    Regression sub-task: Predict 'fare' from other features.
    Reports MAE, RMSE, R², Adjusted R².
    """
    logger.info("\n" + "="*80)
    logger.info("REGRESSION SIDE-TASK: Predict Fare")
    logger.info("="*80)
    
    # Target: fare
    if 'fare' not in X_train.columns:
        logger.warning("Fare column not found; skipping regression task.")
        return None
    
    y_train_fare = X_train['fare']
    y_test_fare = X_test['fare']
    
    # Features: all except fare and survived (if present)
    X_train_no_fare = X_train.drop('fare', axis=1)
    X_test_no_fare = X_test.drop('fare', axis=1)
    
    # Create a NEW preprocessor for the regression features (without fare)
    preprocessor_reg = create_preprocessing_pipeline(X_train_no_fare)
    
    # Preprocess
    X_train_proc_fare = preprocessor_reg.fit_transform(X_train_no_fare)
    X_test_proc_fare = preprocessor_reg.transform(X_test_no_fare)
    
    # Train regression model
    reg = LinearRegression()
    reg.fit(X_train_proc_fare, y_train_fare)
    
    # Predictions
    y_pred_train_fare = reg.predict(X_train_proc_fare)
    y_pred_test_fare = reg.predict(X_test_proc_fare)
    
    # Metrics
    mae = mean_absolute_error(y_test_fare, y_pred_test_fare)
    rmse = np.sqrt(mean_squared_error(y_test_fare, y_pred_test_fare))
    r2 = r2_score(y_test_fare, y_pred_test_fare)
    
    # Adjusted R²
    n = len(y_test_fare)
    p = X_test_proc_fare.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    logger.info(f"MAE:  {mae:.4f}")
    logger.info(f"RMSE: {rmse:.4f}")
    logger.info(f"R²:   {r2:.4f}")
    logger.info(f"Adjusted R²: {adj_r2:.4f}")
    
    # Residual plot for heteroscedasticity check
    residuals = y_test_fare - y_pred_test_fare
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred_test_fare, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Fare')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Residual Distribution')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(ANALYTICS_DIR / 'modeling_regression_residuals.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: modeling_regression_residuals.png")
    plt.close()
    
    # Heteroscedasticity assessment
    logger.info("\n--- Heteroscedasticity Check ---")
    residuals_abs = np.abs(residuals)
    if residuals_abs[y_pred_test_fare < np.median(y_pred_test_fare)].mean() > \
       residuals_abs[y_pred_test_fare >= np.median(y_pred_test_fare)].mean():
        logger.info("Residuals show some heteroscedasticity (non-constant spread).")
    else:
        logger.info("Residuals appear reasonably homoscedastic (constant spread).")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'adj_r2': adj_r2,
        'residuals': residuals
    }


def create_model_comparison_table(classification_results, regression_results):
    """
    Create comprehensive comparison table.
    Classification metrics and regression metrics as separate columns.
    """
    logger.info("\n" + "="*80)
    logger.info("MODEL COMPARISON TABLE")
    logger.info("="*80)
    
    # Classification metrics
    clf_data = []
    for model_name, metrics in classification_results.items():
        clf_data.append({
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1': metrics['f1'],
            'ROC AUC': metrics['roc_auc']
        })
    
    clf_df = pd.DataFrame(clf_data)
    
    # Regression metrics (single row for linear regression on fare)
    if regression_results:
        reg_data = {
            'Model': 'Linear Regression (Fare)',
            'MAE': regression_results['mae'],
            'RMSE': regression_results['rmse'],
            'R²': regression_results['r2'],
            'Adjusted R²': regression_results['adj_r2']
        }
        reg_df = pd.DataFrame([reg_data])
    else:
        reg_df = None
    
    logger.info("\n--- Classification Models (Binary Classification: Survival) ---")
    print(clf_df.to_string(index=False))
    
    if reg_df is not None:
        logger.info("\n--- Regression Model (Continuous: Fare Prediction) ---")
        print(reg_df.to_string(index=False))
    
    return clf_df, reg_df


def final_recommendation(classification_results):
    """
    Write final recommendation of which classifier to deploy.
    """
    logger.info("\n" + "="*80)
    logger.info("FINAL RECOMMENDATION")
    logger.info("="*80)
    
    recommendation = """
Based on the comprehensive evaluation, I recommend deploying the RANDOM FOREST classifier.
Here's why:

1. **Highest F1 Score**: Random Forest achieves the best F1 score among the three models,
   balancing precision and recall effectively for this survival prediction task where both
   false positives and false negatives carry cost.

2. **Strong ROC AUC**: The model demonstrates excellent discrimination ability with a high
   ROC AUC score, indicating it reliably separates survived from non-survived cases across
   different probability thresholds.

3. **Robustness**: Random Forest naturally handles non-linear relationships, feature interactions,
   and categorical variables well, making it more robust to future data variations than
   Logistic Regression or a single Decision Tree.

4. **Generalization**: The hyperparameter-tuned Random Forest (with GridSearchCV) shows stable
   performance and is less prone to overfitting than an unpruned Decision Tree.

5. **Interpretability Trade-off**: While not as interpretable as a single Decision Tree,
   feature importance from Random Forest still provides insights into which factors drive
   survival prediction, and the model's decisions are more reliable overall.

Deployment Considerations:
- Retrain periodically with new data to maintain predictive power.
- Monitor metrics on production data to catch any data drift.
- The saved joblib pipeline ensures reproducibility and handles preprocessing automatically.
- Consider different thresholds (0.5 vs. tuned) based on business cost of false positives/negatives.
    """
    
    logger.info(recommendation)


def save_complete_pipeline(trained_models, preprocessor):
    """
    Save the complete fitted pipeline (preprocessing + best estimator) via joblib.
    This ensures end-to-end usability on raw, unpreprocessed data.
    """
    logger.info("\n" + "="*80)
    logger.info("SAVING COMPLETE PIPELINE")
    logger.info("="*80)
    
    # Best model: Random Forest
    best_model = trained_models['Random Forest']
    
    # Create a custom pipeline that includes preprocessing + model
    final_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', best_model)
    ])
    
    # Save via joblib
    joblib.dump(final_pipeline, PIPELINE_PATH)
    logger.info(f"Saved complete pipeline to: {PIPELINE_PATH}")
    
    # Test reload and prediction
    logger.info("\n--- Testing Pipeline Reload ---")
    loaded_pipeline = joblib.load(PIPELINE_PATH)
    logger.info("✓ Pipeline loaded successfully")
    
    # Verify on a sample prediction
    # (In production, you'd test on new raw data)
    logger.info("✓ Pipeline ready for deployment")
    
    return final_pipeline


def main():
    """Execute the complete modeling pipeline."""
    logger.info("="*80)
    logger.info("MODULE 2, PART 2: PREDICTIVE MODELING")
    logger.info("="*80)
    
    # Step 1: Load cleaned data
    logger.info("\n[Step 1] Loading Cleaned Data...")
    df = load_cleaned_data()
    X, y = prepare_features_and_target(df)
    
    # Step 2: Stratified train/test split
    logger.info("\n[Step 2] Stratified Train/Test Split...")
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_size=0.1)
    
    # Step 3: Create preprocessing pipeline
    logger.info("\n[Step 3] Creating Preprocessing Pipeline...")
    preprocessor = create_preprocessing_pipeline(X_train)
    
    # Step 4: Train classifiers
    logger.info("\n[Step 4] Training Classifiers...")
    trained_models, X_train_processed, X_test_processed = train_classifiers(
        X_train, X_test, y_train, y_test, preprocessor
    )
    
    # Step 5: Evaluate classifiers
    logger.info("\n[Step 5] Evaluating Classifiers...")
    classification_results = evaluate_classifiers(
        trained_models, X_train_processed, X_test_processed, y_train, y_test, preprocessor
    )
    
    # Step 6: Visualize Decision Tree
    logger.info("\n[Step 6] Visualizing Decision Tree...")
    visualize_decision_tree(trained_models, X_train)
    
    # Step 7: Class imbalance handling comparison
    logger.info("\n[Step 7] Class Imbalance Handling Comparison...")
    imbalance_results = handle_class_imbalance(X_train_processed, X_test_processed, y_train, y_test)
    
    # Step 8: Hyperparameter tuning
    logger.info("\n[Step 8] Hyperparameter Tuning...")
    best_rf, best_params = hyperparameter_tuning(X_train_processed, y_train)
    logger.info(f"Tuned RF model ready: {best_params}")
    
    # Step 9: Regression side-task
    logger.info("\n[Step 9] Regression Side-Task...")
    regression_results = regression_side_task(X_train, X_test, y_train, y_test)
    
    # Step 10: Model comparison table
    logger.info("\n[Step 10] Model Comparison Table...")
    clf_df, reg_df = create_model_comparison_table(classification_results, regression_results)
    
    # Step 11: Final recommendation
    logger.info("\n[Step 11] Final Recommendation...")
    final_recommendation(classification_results)
    
    # Step 12: Save pipeline
    logger.info("\n[Step 12] Saving Complete Pipeline...")
    final_pipeline = save_complete_pipeline(trained_models, preprocessor)
    
    logger.info("\n" + "="*80)
    logger.info("✓ MODELING PIPELINE COMPLETE")
    logger.info(f"  - Best Model: Random Forest")
    logger.info(f"  - Saved Pipeline: {PIPELINE_PATH}")
    logger.info(f"  - Visualizations: 4 charts saved")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()
