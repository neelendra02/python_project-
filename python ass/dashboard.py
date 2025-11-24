"""
Data Analytics Dashboard (CLI)
Features:
 - Load CSV or Excel
 - Data cleaning: remove duplicates, handle missing values (drop or fill with mean/median)
 - Statistical summary (mean, median, std) using NumPy (via pandas)
 - Visualizations: bar chart, pie chart, histogram (Matplotlib)
 - Basic prediction: Linear Regression (scikit-learn) between two numeric columns
 - Interactive menu

Usage:
 python dashboard.py
 Then follow the menu and enter path to your dataset when prompted.

NOTE: Replace SAMPLE_PATH below with your dataset path or type path at runtime.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Sample local path from session history (replace with your CSV/XLSX)
SAMPLE_PATH = "D:\\sales_demo.csv"

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.csv']:
        df = pd.read_csv(path)
    elif ext in ['.xls', '.xlsx']:
        df = pd.read_excel(path, engine='openpyxl')
    else:
        raise ValueError("Unsupported file type. Provide .csv, .xls or .xlsx")
    print(f"Loaded dataset: {path}  — shape: {df.shape}")
    return df

def show_head(df, n=5):
    print("\n--- Data Preview (head) ---")
    print(df.head(n))

def data_cleaning(df):
    print("\n--- Data Cleaning ---")
    print("1. Remove duplicates")
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"Removed {before-after} duplicate rows")

    print("2. Handling missing values")
    print("Columns with missing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    if df.isnull().sum().sum() == 0:
        print("No missing values detected.")
        return df

    print("Choose how to handle missing values:")
    print(" a) Drop rows with any missing value")
    print(" b) Fill numeric columns with mean")
    print(" c) Fill numeric columns with median")
    choice = input("Enter choice (a/b/c) [b]: ").strip().lower() or 'b'

    if choice == 'a':
        df = df.dropna()
        print("Dropped rows with missing values.")
    elif choice == 'b':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        print("Filled numeric columns with mean.")
    elif choice == 'c':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        print("Filled numeric columns with median.")
    else:
        print("Invalid choice — no changes made.")
    return df

def statistical_summary(df):
    print("\n--- Statistical Summary (numeric columns) ---")
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        print("No numeric columns in dataset.")
        return
    desc = numeric.describe().T
    # Add median
    medians = numeric.median()
    desc['median'] = medians
    # Display mean, median, std
    for col in numeric.columns:
        mean = desc.loc[col, 'mean']
        median = desc.loc[col, 'median']
        std = desc.loc[col, 'std']
        print(f"{col} -> mean: {mean:.4f}, median: {median:.4f}, std: {std:.4f}")

def visualize(df):
    print("\n--- Visualization Menu ---")
    print("1) Histogram (numeric column)")
    print("2) Bar chart (categorical count)")
    print("3) Pie chart (categorical distribution)")
    choice = input("Enter choice (1/2/3): ").strip()
    if choice == '1':
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            print("No numeric columns.")
            return
        print("Numeric columns:", numeric_cols)
        col = input(f"Choose column for histogram [{numeric_cols[0]}]: ").strip() or numeric_cols[0]
        plt.figure(figsize=(8,5))
        plt.hist(df[col].dropna(), bins=20)
        plt.title(f"Histogram of {col}")
        plt.xlabel(col); plt.ylabel("Frequency")
        plt.show()
    elif choice == '2':
        cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
        if not cat_cols:
            print("No categorical columns.")
            return
        print("Categorical columns:", cat_cols)
        col = input(f"Choose column for bar chart [{cat_cols[0]}]: ").strip() or cat_cols[0]
        counts = df[col].value_counts().head(20)  # top 20
        plt.figure(figsize=(10,5))
        counts.plot(kind='bar')
        plt.title(f"Bar chart of {col} (top categories)")
        plt.xlabel(col); plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.show()
    elif choice == '3':
        cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
        if not cat_cols:
            print("No categorical columns.")
            return
        print("Categorical columns:", cat_cols)
        col = input(f"Choose column for pie chart [{cat_cols[0]}]: ").strip() or cat_cols[0]
        counts = df[col].value_counts().head(10)
        plt.figure(figsize=(7,7))
        counts.plot(kind='pie', autopct='%1.1f%%')
        plt.title(f"Pie chart of {col} (top categories)")
        plt.ylabel('')
        plt.show()
    else:
        print("Invalid choice.")

def basic_prediction(df):
    print("\n--- Basic Prediction (Linear Regression) ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        print("Need at least two numeric columns for linear regression.")
        return
    print("Numeric columns:", numeric_cols)
    x_col = input(f"Choose feature column X [{numeric_cols[0]}]: ").strip() or numeric_cols[0]
    y_col = input(f"Choose target column Y [{numeric_cols[1]}]: ").strip() or numeric_cols[1]
    if x_col not in numeric_cols or y_col not in numeric_cols:
        print("Invalid column choices.")
        return
    df2 = df[[x_col, y_col]].dropna()
    X = df2[[x_col]].values
    y = df2[y_col].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Model: y = {model.coef_[0]:.4f} * x + {model.intercept_:.4f}")
    print(f"MAE: {mae:.4f}  R2: {r2:.4f}")

    # Plot
    plt.figure(figsize=(8,5))
    plt.scatter(X_test, y_test, label='Actual')
    plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
    plt.xlabel(x_col); plt.ylabel(y_col)
    plt.title(f"Linear Regression: {y_col} vs {x_col}")
    plt.legend()
    plt.show()

def save_cleaned(df):
    out = input("Enter filename to save cleaned data (e.g., cleaned.csv) [skip]: ").strip()
    if out:
        df.to_csv(out, index=False)
        print(f"Saved cleaned dataframe to {out}")

def interactive_menu():
    print("=== Data Analytics Dashboard ===")
    path = input(f"Enter path to dataset (.csv or .xlsx) [or press Enter to use sample path]: ").strip()
    if not path:
        path = SAMPLE_PATH
        print(f"Using sample path: {path}  (replace with your dataset path if needed)")
    try:
        df = load_data(path)
    except Exception as e:
        print("Error loading dataset:", e)
        return

    while True:
        print("\n--- Main Menu ---")
        print("1) Preview data")
        print("2) Data cleaning (duplicates + missing)")
        print("3) Statistical summary")
        print("4) Visualization")
        print("5) Basic prediction (linear regression)")
        print("6) Save cleaned data")
        print("0) Exit")
        choice = input("Enter choice: ").strip()
        if choice == '1':
            show_head(df, n=10)
        elif choice == '2':
            df = data_cleaning(df)
        elif choice == '3':
            statistical_summary(df)
        elif choice == '4':
            visualize(df)
        elif choice == '5':
            basic_prediction(df)
        elif choice == '6':
            save_cleaned(df)
        elif choice == '0':
            print("Exiting. Goodbye.")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    interactive_menu()
