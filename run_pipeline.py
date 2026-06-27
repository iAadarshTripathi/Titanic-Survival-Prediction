"""
Titanic Survival Prediction - Machine Learning Pipeline
This script runs the end-to-end ML pipeline: data loading, preprocessing,
exploratory data analysis (EDA), model training, evaluation, and model saving.
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def setup_directories():
    """Ensure data, model, and results directories exist."""
    for folder in ['data', 'model', 'results']:
        os.makedirs(folder, exist_ok=True)
    print("Directory structure verified/created.")

def load_data(file_path):
    """Load the dataset and display basic statistics."""
    print("=" * 50)
    print("STEP 1: DATA LOADING")
    print("=" * 50)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
        
    df = pd.read_csv(file_path)
    
    print(f"Dataset Shape: {df.shape}")
    print("\nFirst Five Rows:")
    print(df.head())
    
    print("\nData Types:")
    print(df.dtypes)
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\nSummary Statistics:")
    print(df.describe(include='all'))
    
    return df

def run_eda(df):
    """Generate and save professional exploratory data analysis plots."""
    print("\n" + "=" * 50)
    print("STEP 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 50)
    
    # Set premium aesthetic styles
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.edgecolor'] = '#CCCCCC'
    plt.rcParams['axes.linewidth'] = 0.8
    
    # Custom color palette (modern, harmonious)
    palette_primary = ["#2A9D8F", "#E76F51", "#F4A261", "#E9C46A", "#457B9D"]
    sns.set_palette(palette_primary)
    
    # 1. Missing Values Heatmap (results/missing_values.png)
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
    plt.title('Missing Values Heatmap (Raw Data)', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('results/missing_values.png', dpi=300)
    plt.close()
    print("Saved results/missing_values.png")
    
    # 2. Survival Distribution (results/survival_distribution.png)
    # Includes overall survival count and breakdown by passenger class
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Overall Survival
    sns.countplot(x='Survived', data=df, ax=axes[0], hue='Survived', legend=False, palette=["#E76F51", "#2A9D8F"])
    axes[0].set_title('Overall Survival Count', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xticklabels(['Deceased (0)', 'Survived (1)'])
    axes[0].set_xlabel('Survival Status')
    axes[0].set_ylabel('Passenger Count')
    
    # Add counts on top of bars
    for p in axes[0].patches:
        axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height() + 5),
                         ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    # Right: Survival by Passenger Class
    sns.countplot(x='Pclass', hue='Survived', data=df, ax=axes[1], palette=["#E76F51", "#2A9D8F"])
    axes[1].set_title('Survival Count by Passenger Class', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel('Passenger Class (Pclass)')
    axes[1].set_ylabel('Passenger Count')
    axes[1].legend(['Deceased (0)', 'Survived (1)'], loc='upper left')
    
    # Add counts on top of bars for right subplot
    for p in axes[1].patches:
        if p.get_height() > 0:
            axes[1].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height() + 3),
                             ha='center', va='bottom', fontsize=9)
            
    plt.suptitle('Survival Distribution & Pclass Impact', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('results/survival_distribution.png', dpi=300)
    plt.close()
    print("Saved results/survival_distribution.png")
    
    # 3. Gender Distribution (results/gender_distribution.png)
    # Includes gender counts and survival breakdown by gender
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Gender count
    sns.countplot(x='Sex', data=df, ax=axes[0], hue='Sex', legend=False, palette=["#457B9D", "#F4A261"])
    axes[0].set_title('Passenger Gender Distribution', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xlabel('Gender')
    axes[0].set_ylabel('Passenger Count')
    for p in axes[0].patches:
        axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height() + 5),
                         ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    # Right: Survival by Gender
    sns.countplot(x='Sex', hue='Survived', data=df, ax=axes[1], palette=["#E76F51", "#2A9D8F"])
    axes[1].set_title('Survival Status by Gender', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel('Gender')
    axes[1].set_ylabel('Passenger Count')
    axes[1].legend(['Deceased (0)', 'Survived (1)'], loc='upper right')
    for p in axes[1].patches:
        if p.get_height() > 0:
            axes[1].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height() + 3),
                             ha='center', va='bottom', fontsize=9)
            
    plt.suptitle('Gender Distribution & Survival Rates', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('results/gender_distribution.png', dpi=300)
    plt.close()
    print("Saved results/gender_distribution.png")
    
    # 4. Age Distribution (results/age_distribution.png)
    # Includes Age distribution and Fare distribution side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Age distribution
    sns.histplot(x='Age', data=df, kde=True, ax=axes[0], color='#2A9D8F', bins=30)
    axes[0].set_title('Passenger Age Distribution', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xlabel('Age (Years)')
    axes[0].set_ylabel('Density / Count')
    
    # Right: Fare distribution
    sns.histplot(x='Fare', data=df, kde=True, ax=axes[1], color='#E76F51', bins=30)
    axes[1].set_title('Passenger Fare Distribution', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel('Fare (USD)')
    axes[1].set_ylabel('Density / Count')
    
    plt.suptitle('Numerical Feature Distributions: Age & Fare', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('results/age_distribution.png', dpi=300)
    plt.close()
    print("Saved results/age_distribution.png")
    
    # 5. Preprocess a copy of the dataframe temporarily to compute correlations and pairplots
    # This ensures correlation_heatmap and pairplot are clean and numerical
    df_temp = df.copy()
    df_temp['Age'] = df_temp['Age'].fillna(df_temp['Age'].median())
    df_temp['Embarked'] = df_temp['Embarked'].fillna(df_temp['Embarked'].mode()[0])
    df_temp['FamilySize'] = df_temp['SibSp'] + df_temp['Parch'] + 1
    df_temp['Sex'] = df_temp['Sex'].map({'male': 0, 'female': 1})
    df_temp['Embarked'] = df_temp['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    df_temp = df_temp.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')
    
    # 6. Correlation Heatmap (results/correlation_heatmap.png)
    plt.figure(figsize=(10, 8))
    corr = df_temp.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', square=True, 
                linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('results/correlation_heatmap.png', dpi=300)
    plt.close()
    print("Saved results/correlation_heatmap.png")
    
    # 7. Pairplot (results/pairplot.png)
    # Focus on key features: Age, Fare, FamilySize, Pclass
    pairplot_cols = ['Survived', 'Age', 'Fare', 'FamilySize', 'Pclass']
    plt.figure(figsize=(12, 12))
    g = sns.pairplot(df_temp[pairplot_cols], hue='Survived', palette=["#E76F51", "#2A9D8F"], 
                     diag_kind='kde', corner=True, height=2.5)
    g.fig.suptitle('Pairplot of Numerical Features', fontsize=16, fontweight='bold', y=1.02)
    g.savefig('results/pairplot.png', dpi=300)
    plt.close()
    print("Saved results/pairplot.png")

def preprocess_data(df):
    """Clean, engineer features, encode variables, scale, and split the dataset."""
    print("\n" + "=" * 50)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 50)
    
    df_clean = df.copy()
    
    # Handle missing values
    # Age: Fill with median
    age_median = df_clean['Age'].median()
    df_clean['Age'] = df_clean['Age'].fillna(age_median)
    print(f"Imputed missing Age values with median: {age_median}")
    
    # Embarked: Fill with mode
    embarked_mode = df_clean['Embarked'].mode()[0]
    df_clean['Embarked'] = df_clean['Embarked'].fillna(embarked_mode)
    print(f"Imputed missing Embarked values with mode: {embarked_mode}")
    
    # Create new feature FamilySize = SibSp + Parch + 1
    df_clean['FamilySize'] = df_clean['SibSp'] + df_clean['Parch'] + 1
    print("Created feature: FamilySize = SibSp + Parch + 1")
    
    # Encode categorical variables: Sex and Embarked
    df_clean['Sex'] = df_clean['Sex'].map({'male': 0, 'female': 1})
    df_clean['Embarked'] = df_clean['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    print("Encoded Sex (male: 0, female: 1) and Embarked (C: 0, Q: 1, S: 2)")
    
    # Drop features
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df_clean = df_clean.drop(columns=drop_cols)
    print(f"Dropped features: {drop_cols}")
    
    # Separate target and features
    X = df_clean.drop(columns=['Survived'])
    y = df_clean['Survived']
    
    # Split into 80% Training and 20% Testing (random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train/Test split completed. Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    # Scale numerical features using StandardScaler
    scaler = StandardScaler()
    
    # Fit scaler on X_train, transform both X_train and X_test
    # This prevents data leakage from the test set
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert scaled features back to DataFrames to retain column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    print("Numerical features scaled using StandardScaler.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

def train_models(X_train, y_train):
    """Train Logistic Regression and Random Forest Classifiers."""
    print("\n" + "=" * 50)
    print("STEP 4: MODEL BUILDING")
    print("=" * 50)
    
    # Model 1: Logistic Regression
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    print("Logistic Regression model trained.")
    
    # Model 2: Random Forest Classifier
    rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
    rf_model.fit(X_train, y_train)
    print("Random Forest Classifier model trained.")
    
    return lr_model, rf_model

def evaluate_models(lr_model, rf_model, X_test, y_test, feature_names):
    """Evaluate models, plot confusion matrices and feature importance, and save metrics."""
    print("\n" + "=" * 50)
    print("STEP 5 & 6: MODEL EVALUATION & FEATURE IMPORTANCE")
    print("=" * 50)
    
    # Predictions
    y_pred_lr = lr_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)
    
    # Compute Metrics for Logistic Regression
    acc_lr = accuracy_score(y_test, y_pred_lr)
    prec_lr = precision_score(y_test, y_pred_lr)
    rec_lr = recall_score(y_test, y_pred_lr)
    f1_lr = f1_score(y_test, y_pred_lr)
    cm_lr = confusion_matrix(y_test, y_pred_lr)
    
    # Compute Metrics for Random Forest
    acc_rf = accuracy_score(y_test, y_pred_rf)
    prec_rf = precision_score(y_test, y_pred_rf)
    rec_rf = recall_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf)
    cm_rf = confusion_matrix(y_test, y_pred_rf)
    
    print("\nLogistic Regression Classification Report:")
    print(classification_report(y_test, y_pred_lr))
    
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, y_pred_rf))
    
    # Save confusion matrix for Logistic Regression
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Deceased', 'Survived'], yticklabels=['Deceased', 'Survived'])
    plt.title('Logistic Regression Confusion Matrix', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix_lr.png', dpi=300)
    plt.close()
    print("Saved results/confusion_matrix_lr.png")
    
    # Save confusion matrix for Random Forest
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', cbar=False,
                xticklabels=['Deceased', 'Survived'], yticklabels=['Deceased', 'Survived'])
    plt.title('Random Forest Confusion Matrix', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix_rf.png', dpi=300)
    plt.close()
    print("Saved results/confusion_matrix_rf.png")
    
    # STEP 6: Feature Importance (Random Forest)
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
    plt.title('Random Forest Feature Importance', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Relative Importance')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=300)
    plt.close()
    print("Saved results/feature_importance.png")
    
    # Create Comparison Table
    metrics_data = {
        'Model': ['Logistic Regression', 'Random Forest'],
        'Accuracy': [acc_lr, acc_rf],
        'Precision': [prec_lr, prec_rf],
        'Recall': [rec_lr, rec_rf],
        'F1 Score': [f1_lr, f1_rf]
    }
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_csv('results/metrics.csv', index=False)
    print("\nMetrics comparison saved to results/metrics.csv")
    print(metrics_df.to_string(index=False))
    
    # Create Comparison Graph (results/model_comparison.png)
    metrics_melted = pd.melt(metrics_df, id_vars='Model', var_name='Metric', value_name='Value')
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric', y='Value', hue='Model', data=metrics_melted, palette=['#457B9D', '#2A9D8F'])
    plt.title('Model Performance Comparison', fontsize=13, fontweight='bold', pad=15)
    plt.ylabel('Score')
    plt.ylim(0, 1.0)
    for p in plt.gca().patches:
        height = p.get_height()
        if height > 0:
            plt.gca().annotate(f'{height:.4f}', (p.get_x() + p.get_width() / 2., height + 0.02),
                               ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=300)
    plt.close()
    print("Saved results/model_comparison.png")

def save_models(lr_model, rf_model):
    """Serialize and save the trained model files."""
    print("\n" + "=" * 50)
    print("STEP 7: SAVE MODELS")
    print("=" * 50)
    
    with open('model/logistic_regression.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    print("Saved model/logistic_regression.pkl")
    
    with open('model/random_forest.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    print("Saved model/random_forest.pkl")

def main():
    setup_directories()
    
    # 1. Load Data
    raw_df = load_data('data/train.csv')
    
    # 2. Exploratory Data Analysis
    run_eda(raw_df)
    
    # 3. Preprocess Data
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(raw_df)
    
    # 4. Train Models
    lr_model, rf_model = train_models(X_train, y_train)
    
    # 5. Evaluate Models
    evaluate_models(lr_model, rf_model, X_test, y_test, feature_names)
    
    # 6. Save Models
    save_models(lr_model, rf_model)
    
    print("\nML Pipeline executed successfully. All output files are ready.")

if __name__ == "__main__":
    main()
