"""
Exploratory Data Analysis for the Customer Churn dataset.
Generates summary stats and saves charts to data/eda_charts/

Run: python3 eda.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "data/eda_charts"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("data/customers.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(df.shape)
print(df.dtypes)
print("\nMissing values:\n", df.isnull().sum().sum())
print("\nChurn distribution:\n", df["Churn"].value_counts())

# 1. Churn rate by contract type
plt.figure(figsize=(6, 4))
churn_by_contract = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
churn_by_contract["Yes"].sort_values().plot(kind="barh", color="#f5564a")
plt.xlabel("Churn rate (%)")
plt.title("Churn Rate by Contract Type")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/churn_by_contract.png", dpi=120)
plt.close()

# 2. Churn rate by tenure bucket
df["tenure_bucket"] = pd.cut(
    df["tenure"], bins=[0, 12, 24, 48, 72],
    labels=["0-12mo", "13-24mo", "25-48mo", "49-72mo"]
)
plt.figure(figsize=(6, 4))
churn_by_tenure = pd.crosstab(df["tenure_bucket"], df["Churn"], normalize="index") * 100
churn_by_tenure["Yes"].plot(kind="bar", color="#5ee6c8")
plt.ylabel("Churn rate (%)")
plt.title("Churn Rate by Tenure Bucket")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/churn_by_tenure.png", dpi=120)
plt.close()

# 3. Monthly charges distribution by churn
plt.figure(figsize=(6, 4))
df[df["Churn"] == "Yes"]["MonthlyCharges"].plot(kind="density", label="Churned", color="#f5564a")
df[df["Churn"] == "No"]["MonthlyCharges"].plot(kind="density", label="Retained", color="#3ddc84")
plt.xlabel("Monthly Charges ($)")
plt.title("Monthly Charges Distribution: Churned vs Retained")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/charges_distribution.png", dpi=120)
plt.close()

print(f"\nCharts saved to {OUT_DIR}/")
