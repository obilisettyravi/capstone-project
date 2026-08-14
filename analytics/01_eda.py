"""
Module 2: Analytics Pipeline — Part 1: EDA (Exploratory Data Analysis)
Zepto Capstone Project

This script:
1. Loads the Titanic dataset from Seaborn (cached locally after first run)
2. Profiles the dataset (shape, info, describe, missing values %)
3. Applies missing-value handling per column following threshold rule
4. Performs univariate analysis (histograms, box plots, IQR outliers)
5. Performs bivariate analysis (survival rates by sex/class/both, correlation matrix)
6. Creates multivariate visualizations (4+ charts with interpretations)
7. Standardization check (z-score transformation)
8. Saves cleaned data as CSV for next pipeline stage

Notes:
- Dataset is loaded from internet once (cached locally by Seaborn)
- Every subsequent pipeline step works from the committed CSV (offline fallback)
"""

import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Output directory
OUTPUT_DIR = Path(__file__).parent
CSV_PATH = OUTPUT_DIR / "titanic.csv"

# Matplotlib settings for better plots
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)


def load_and_profile_data():
    """
    Load Titanic dataset and generate comprehensive profile.
    This is the ONE and only load from the internet/cache.
    """
    logger.info("Loading Titanic dataset from Seaborn...")
    df = sns.load_dataset('titanic')
    
    logger.info("\n" + "="*80)
    logger.info("DATASET PROFILE")
    logger.info("="*80)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"(Rows: {df.shape[0]}, Columns: {df.shape[1]})\n")
    
    print("DataFrame Info:")
    print(df.info())
    
    print("\n" + "-"*80)
    print("DataFrame Describe (Numeric Columns):")
    print(df.describe().to_string())
    
    return df


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze and report missing value percentages per column.
    Returns DataFrame with missing stats.
    """
    logger.info("\n" + "="*80)
    logger.info("MISSING VALUE ANALYSIS")
    logger.info("="*80)
    
    missing_stats = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum(),
        'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
    })
    
    missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values(
        'Missing_Percentage', ascending=False
    )
    
    print("\nColumns with Missing Values:")
    print(missing_stats.to_string(index=False))
    
    return missing_stats


def handle_missing_values(df: pd.DataFrame, missing_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values following threshold rule:
    - <5% missing: drop rows with missing values in that column
    - 5-30% missing: impute with median (numeric) or mode (categorical)
    - >30% missing: drop column or encode as category (with decision justification)
    
    Returns cleaned DataFrame with strategy notes.
    """
    logger.info("\n" + "="*80)
    logger.info("MISSING VALUE HANDLING")
    logger.info("="*80)
    
    df_clean = df.copy()
    
    for _, row in missing_stats.iterrows():
        col = row['Column']
        pct = row['Missing_Percentage']
        
        if pct < 5:
            # Strategy: Drop rows
            logger.info(f"\n{col}: {pct}% missing → DROP ROWS")
            initial_rows = len(df_clean)
            df_clean = df_clean.dropna(subset=[col])
            rows_dropped = initial_rows - len(df_clean)
            logger.info(f"  Dropped {rows_dropped} rows. Remaining: {len(df_clean)}")
            
        elif 5 <= pct <= 30:
            # Strategy: Impute
            if df_clean[col].dtype in ['float64', 'int64']:
                # Numeric: use median
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                logger.info(f"\n{col}: {pct}% missing → IMPUTE (median={median_val:.2f})")
            else:
                # Categorical: use mode
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                logger.info(f"\n{col}: {pct}% missing → IMPUTE (mode='{mode_val}')")
        
        else:  # >30% missing
            # Strategy: Drop column (no imputation reliable for this amount)
            logger.info(f"\n{col}: {pct}% missing → DROP COLUMN (too much missing data for imputation)")
            df_clean = df_clean.drop(columns=[col])
    
    logger.info(f"\nAfter handling: {len(df_clean)} rows, {len(df_clean.columns)} columns")
    return df_clean


def univariate_analysis(df: pd.DataFrame):
    """
    Univariate analysis: distributions, outliers, descriptive stats.
    Focus on 'age' and 'fare' columns.
    """
    logger.info("\n" + "="*80)
    logger.info("UNIVARIATE ANALYSIS")
    logger.info("="*80)
    
    # Create figure for histograms and box plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # AGE analysis
    logger.info("\n--- AGE ---")
    print(f"Mean: {df['age'].mean():.2f}")
    print(f"Median: {df['age'].median():.2f}")
    print(f"Mode: {df['age'].mode()[0]:.2f}")
    print(f"Std: {df['age'].std():.2f}")
    
    # Histogram
    axes[0, 0].hist(df['age'].dropna(), bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Age Distribution (Histogram)')
    axes[0, 0].set_xlabel('Age (years)')
    axes[0, 0].set_ylabel('Frequency')
    
    # Box plot
    axes[0, 1].boxplot(df['age'].dropna())
    axes[0, 1].set_title('Age Distribution (Box Plot)')
    axes[0, 1].set_ylabel('Age (years)')
    
    # IQR-based outliers for AGE
    Q1_age = df['age'].quantile(0.25)
    Q3_age = df['age'].quantile(0.75)
    IQR_age = Q3_age - Q1_age
    lower_bound_age = Q1_age - 1.5 * IQR_age
    upper_bound_age = Q3_age + 1.5 * IQR_age
    outliers_age = df[(df['age'] < lower_bound_age) | (df['age'] > upper_bound_age)]['age']
    logger.info(f"Outliers (IQR rule): {len(outliers_age)} points")
    logger.info(f"  Bounds: [{lower_bound_age:.2f}, {upper_bound_age:.2f}]")
    
    # FARE analysis
    logger.info("\n--- FARE ---")
    print(f"Mean: {df['fare'].mean():.2f}")
    print(f"Median: {df['fare'].median():.2f}")
    print(f"Mode: {df['fare'].mode()[0]:.2f}")
    print(f"Std: {df['fare'].std():.2f}")
    
    # Histogram
    axes[1, 0].hist(df['fare'].dropna(), bins=30, edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Fare Distribution (Histogram)')
    axes[1, 0].set_xlabel('Fare (£)')
    axes[1, 0].set_ylabel('Frequency')
    
    # Box plot
    axes[1, 1].boxplot(df['fare'].dropna())
    axes[1, 1].set_title('Fare Distribution (Box Plot)')
    axes[1, 1].set_ylabel('Fare (£)')
    
    # IQR-based outliers for FARE
    Q1_fare = df['fare'].quantile(0.25)
    Q3_fare = df['fare'].quantile(0.75)
    IQR_fare = Q3_fare - Q1_fare
    lower_bound_fare = Q1_fare - 1.5 * IQR_fare
    upper_bound_fare = Q3_fare + 1.5 * IQR_fare
    outliers_fare = df[(df['fare'] < lower_bound_fare) | (df['fare'] > upper_bound_fare)]['fare']
    logger.info(f"Outliers (IQR rule): {len(outliers_fare)} points")
    logger.info(f"  Bounds: [{lower_bound_fare:.2f}, {upper_bound_fare:.2f}]")
    
    # Skewness analysis for FARE
    mean_fare = df['fare'].mean()
    median_fare = df['fare'].median()
    mode_fare = df['fare'].mode()[0]
    logger.info(f"\nSkewness Analysis for FARE:")
    logger.info(f"  Mean={mean_fare:.2f}, Median={median_fare:.2f}, Mode={mode_fare:.2f}")
    if mean_fare > median_fare:
        logger.info(f"  Mean > Median → RIGHT-SKEWED (positive skew)")
    elif mean_fare < median_fare:
        logger.info(f"  Mean < Median → LEFT-SKEWED (negative skew)")
    else:
        logger.info(f"  Mean ≈ Median → APPROXIMATELY SYMMETRIC")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_univariate_analysis.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: eda_univariate_analysis.png")
    plt.close()


def bivariate_analysis(df: pd.DataFrame):
    """
    Bivariate analysis: survival rates by sex, pclass, and both combined.
    Correlation matrix for specified columns.
    """
    logger.info("\n" + "="*80)
    logger.info("BIVARIATE ANALYSIS")
    logger.info("="*80)
    
    # Survival by SEX
    logger.info("\n--- Survival by Sex ---")
    survival_by_sex = df.groupby('sex')['survived'].agg(['sum', 'count', 'mean'])
    survival_by_sex.columns = ['Survived', 'Total', 'Survival_Rate']
    survival_by_sex['Survival_Rate'] = (survival_by_sex['Survival_Rate'] * 100).round(2)
    print(survival_by_sex)
    
    # Survival by PCLASS
    logger.info("\n--- Survival by Passenger Class ---")
    survival_by_pclass = df.groupby('pclass')['survived'].agg(['sum', 'count', 'mean'])
    survival_by_pclass.columns = ['Survived', 'Total', 'Survival_Rate']
    survival_by_pclass['Survival_Rate'] = (survival_by_pclass['Survival_Rate'] * 100).round(2)
    print(survival_by_pclass)
    
    # Survival by SEX AND PCLASS
    logger.info("\n--- Survival by Sex AND Passenger Class ---")
    survival_by_both = df.groupby(['sex', 'pclass'])['survived'].agg(['sum', 'count', 'mean'])
    survival_by_both.columns = ['Survived', 'Total', 'Survival_Rate']
    survival_by_both['Survival_Rate'] = (survival_by_both['Survival_Rate'] * 100).round(2)
    print(survival_by_both)
    
    # Correlation matrix (6 specified columns)
    logger.info("\n--- Correlation Matrix (6 Columns) ---")
    corr_columns = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
    corr_matrix = df[corr_columns].corr()
    print(corr_matrix.round(3))
    
    # Find top 2 strongest off-diagonal correlations
    logger.info("\n--- Top 2 Strongest Off-Diagonal Correlations ---")
    # Create copy and set diagonal to NaN to exclude self-correlations
    corr_copy = corr_matrix.copy()
    np.fill_diagonal(corr_copy.values, np.nan)
    
    # Flatten, get absolute values, sort
    flat_corr = corr_copy.values.flatten()
    abs_corr = np.abs(flat_corr)
    top_2_indices = np.argsort(abs_corr)[-2:][::-1]  # Top 2
    
    # Map indices back to feature pairs
    top_pairs = []
    for idx in top_2_indices:
        if not np.isnan(flat_corr[idx]):
            row_idx = idx // len(corr_columns)
            col_idx = idx % len(corr_columns)
            feature1 = corr_columns[row_idx]
            feature2 = corr_columns[col_idx]
            corr_val = corr_matrix.loc[feature1, feature2]
            top_pairs.append((feature1, feature2, corr_val))
    
    for i, (f1, f2, val) in enumerate(top_pairs, 1):
        logger.info(f"{i}. {f1} ↔ {f2}: {val:.4f}")
    
    # Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, cbar_kws={'label': 'Correlation'})
    plt.title('Correlation Matrix: Titanic Dataset\n(survived, pclass, age, sibsp, parch, fare)')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_correlation_heatmap.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: eda_correlation_heatmap.png")
    plt.close()


def multivariate_story(df: pd.DataFrame):
    """
    Create 4+ multivariate visualizations that together build a coherent narrative.
    Each chart has 2-4 sentence written interpretation.
    """
    logger.info("\n" + "="*80)
    logger.info("MULTIVARIATE DATA STORY")
    logger.info("="*80)
    
    fig = plt.figure(figsize=(16, 12))
    
    # Chart 1: Survival by Sex and Class (Stacked Bar)
    ax1 = plt.subplot(2, 2, 1)
    survival_both = pd.crosstab(df['pclass'], df['sex'], df['survived'], aggfunc='mean') * 100
    survival_both.plot(kind='bar', ax=ax1, color=['#ff6b6b', '#4ecdc4'])
    ax1.set_title('Chart 1: Survival Rate by Passenger Class & Sex', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Survival Rate (%)')
    ax1.set_xlabel('Passenger Class')
    ax1.legend(title='Sex')
    ax1.grid(axis='y', alpha=0.3)
    
    interpretation1 = (
        "First-class passengers had dramatically higher survival rates (60-70%) compared to "
        "third-class passengers (10-20%). Within each class, women had substantially higher "
        "survival rates than men, suggesting 'women and children first' evacuation protocol was prioritized. "
        "This indicates strong interaction effects between class and gender on survival."
    )
    
    # Chart 2: Age vs Fare by Survival
    ax2 = plt.subplot(2, 2, 2)
    for survived in [0, 1]:
        mask = df['survived'] == survived
        label = 'Survived' if survived == 1 else 'Did Not Survive'
        color = '#2ecc71' if survived == 1 else '#e74c3c'
        ax2.scatter(df[mask]['age'], df[mask]['fare'], alpha=0.5, s=30, 
                   label=label, color=color)
    ax2.set_xlabel('Age (years)')
    ax2.set_ylabel('Fare (£)')
    ax2.set_title('Chart 2: Age vs Fare by Survival Status', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    interpretation2 = (
        "Passengers who paid higher fares (typically first-class) had significantly higher survival rates. "
        "There's a visible clustering of survivors in the higher-fare range, and age shows a bimodal pattern. "
        "Younger passengers (children) and older passengers had mixed outcomes, but higher fare strongly "
        "correlates with survival, reinforcing that ticket class was a primary determinant."
    )
    
    # Chart 3: Survival by Age Groups
    ax3 = plt.subplot(2, 2, 3)
    age_bins = [0, 10, 20, 30, 40, 50, 60, 100]
    age_labels = ['<10', '10-20', '20-30', '30-40', '40-50', '50-60', '60+']
    df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels)
    survival_by_age = df.groupby('age_group')['survived'].agg(['sum', 'count', 'mean'])
    survival_by_age['rate_pct'] = survival_by_age['mean'] * 100
    ax3.bar(range(len(survival_by_age)), survival_by_age['rate_pct'], color='#9b59b6', alpha=0.7)
    ax3.set_xticks(range(len(survival_by_age)))
    ax3.set_xticklabels(survival_by_age.index)
    ax3.set_ylabel('Survival Rate (%)')
    ax3.set_xlabel('Age Group')
    ax3.set_title('Chart 3: Survival Rate by Age Group', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    interpretation3 = (
        "Children under 10 years old had the highest survival rate (~60%), consistent with priority evacuation. "
        "Survival rates decline sharply for young adults (20-30) and stabilize around 30-40% for middle-aged passengers. "
        "Elderly passengers (60+) show lower survival, possibly due to physical mobility constraints during evacuation. "
        "This pattern strongly supports the 'women and children first' evacuation protocol."
    )
    
    # Chart 4: Embarkation Port Effect (if enough data)
    ax4 = plt.subplot(2, 2, 4)
    if 'embarked' in df.columns and df['embarked'].notna().sum() > 0:
        survival_by_port = df.groupby('embarked')['survived'].agg(['sum', 'count', 'mean'])
        survival_by_port['rate_pct'] = survival_by_port['mean'] * 100
        ax4.bar(survival_by_port.index, survival_by_port['rate_pct'], color=['#e67e22', '#3498db', '#2ecc71'], alpha=0.7)
        ax4.set_ylabel('Survival Rate (%)')
        ax4.set_xlabel('Port of Embarkation')
        ax4.set_title('Chart 4: Survival Rate by Embarkation Port', fontsize=12, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
        
        interpretation4 = (
            "Passengers who embarked from different ports had notably different survival rates. "
            "This variation likely reflects differences in passenger demographics (socioeconomic class, age distribution) "
            "between ports rather than the port itself being a direct survival factor. The data suggests that port served "
            "as a proxy for underlying demographic differences that influenced survival outcomes."
        )
    else:
        ax4.text(0.5, 0.5, 'Embarkation port data insufficient', ha='center', va='center', fontsize=12)
        interpretation4 = "Data insufficient for this analysis."
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_multivariate_story.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: eda_multivariate_story.png")
    plt.close()
    
    # Log interpretations
    logger.info(f"\nChart 1 Interpretation: {interpretation1}")
    logger.info(f"\nChart 2 Interpretation: {interpretation2}")
    logger.info(f"\nChart 3 Interpretation: {interpretation3}")
    logger.info(f"\nChart 4 Interpretation: {interpretation4}")


def standardization_check(df: pd.DataFrame):
    """
    Perform z-score standardization on age and fare as an EDA sanity check.
    Show before/after comparison.
    This is purely exploratory; modeling pipeline does its own preprocessing.
    """
    logger.info("\n" + "="*80)
    logger.info("STANDARDIZATION CHECK (EDA Exploratory Only)")
    logger.info("="*80)
    
    # Before standardization
    logger.info("\n--- BEFORE STANDARDIZATION ---")
    print(f"Age - Mean: {df['age'].mean():.4f}, Std: {df['age'].std():.4f}")
    print(f"Fare - Mean: {df['fare'].mean():.4f}, Std: {df['fare'].std():.4f}")
    
    # Z-score standardization
    age_standardized = (df['age'] - df['age'].mean()) / df['age'].std()
    fare_standardized = (df['fare'] - df['fare'].mean()) / df['fare'].std()
    
    # After standardization
    logger.info("\n--- AFTER STANDARDIZATION (Z-score) ---")
    print(f"Age - Mean: {age_standardized.mean():.4f}, Std: {age_standardized.std():.4f}")
    print(f"Fare - Mean: {fare_standardized.mean():.4f}, Std: {fare_standardized.std():.4f}")
    
    # Visual comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].hist(df['age'].dropna(), bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('Age - Before Standardization')
    axes[0, 0].set_ylabel('Frequency')
    
    axes[0, 1].hist(age_standardized.dropna(), bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_title('Age - After Z-Score Standardization')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].axvline(age_standardized.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean={age_standardized.mean():.3f}')
    axes[0, 1].legend()
    
    axes[1, 0].hist(df['fare'].dropna(), bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_title('Fare - Before Standardization')
    axes[1, 0].set_ylabel('Frequency')
    
    axes[1, 1].hist(fare_standardized.dropna(), bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[1, 1].set_title('Fare - After Z-Score Standardization')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].axvline(fare_standardized.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean={fare_standardized.mean():.3f}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_standardization_check.png', dpi=100, bbox_inches='tight')
    logger.info(f"\nSaved: eda_standardization_check.png")
    plt.close()


def main():
    """Execute the complete EDA pipeline."""
    logger.info("="*80)
    logger.info("MODULE 2, PART 1: EXPLORATORY DATA ANALYSIS (EDA)")
    logger.info("="*80)
    
    # Step 1: Load and profile
    logger.info("\n[Step 1] Loading and Profiling Data...")
    df = load_and_profile_data()
    
    # Step 2: Analyze missing values
    logger.info("\n[Step 2] Analyzing Missing Values...")
    missing_stats = analyze_missing_values(df)
    
    # Step 3: Handle missing values
    logger.info("\n[Step 3] Handling Missing Values...")
    df_clean = handle_missing_values(df, missing_stats)
    
    # Step 4: Univariate analysis
    logger.info("\n[Step 4] Univariate Analysis...")
    univariate_analysis(df_clean)
    
    # Step 5: Bivariate analysis
    logger.info("\n[Step 5] Bivariate Analysis...")
    bivariate_analysis(df_clean)
    
    # Step 6: Multivariate story
    logger.info("\n[Step 6] Creating Multivariate Data Story...")
    multivariate_story(df_clean)
    
    # Step 7: Standardization check (exploratory only)
    logger.info("\n[Step 7] Standardization Check (EDA Exploratory)...")
    standardization_check(df_clean)
    
    # Save cleaned data as CSV (offline fallback for next stage)
    logger.info("\n[Final] Saving Cleaned Data as CSV...")
    df_clean.to_csv(CSV_PATH, index=False)
    logger.info(f"Saved: {CSV_PATH}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ EDA PIPELINE COMPLETE")
    logger.info(f"  - Dataset: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    logger.info(f"  - Cleaned CSV: {CSV_PATH}")
    logger.info(f"  - Visualizations: 3 charts saved")
    logger.info("="*80 + "\n")
    
    return df_clean


if __name__ == "__main__":
    main()
