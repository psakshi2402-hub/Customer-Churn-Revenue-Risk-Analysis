# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

sns.set_style("whitegrid")

# 2. LOAD DATASET

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# 3. DATA CLEANING

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df.dropna(inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

# 4. TARGET COLUMN

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# 5. BASIC BUSINESS METRICS

total_customers = len(df)

churned_customers = len(
    df[df["Churn"] == 1]
)

churn_rate = (
    churned_customers /
    total_customers
) * 100

revenue_risk = df[
    df["Churn"] == 1
]["MonthlyCharges"].sum()

avg_monthly_revenue = df[
    "MonthlyCharges"
].mean()

print("\n==============================")
print("BUSINESS SUMMARY")
print("==============================")

print("Total Customers:",
      total_customers)

print("Churned Customers:",
      churned_customers)

print("Churn Rate:",
      round(churn_rate, 2), "%")

print("Revenue At Risk: $",
      round(revenue_risk, 2))

print("Average Monthly Revenue: $",
      round(avg_monthly_revenue, 2))

# 6. CHURN DISTRIBUTION

plt.figure(figsize=(6,4))

sns.countplot(
    x="Churn",
    data=df
)

plt.title(
    "Customer Churn Distribution"
)

plt.show()

# 7. CONTRACT ANALYSIS
plt.figure(figsize=(8,5))

sns.countplot(
    x="Contract",
    hue="Churn",
    data=df
)

plt.title(
    "Churn by Contract Type"
)

plt.xticks(rotation=20)

plt.show()

# 8. INTERNET SERVICE ANALYSIS

plt.figure(figsize=(8,5))

sns.barplot(
    x="InternetService",
    y="Churn",
    data=df
)

plt.title(
    "Churn Rate by Internet Service"
)

plt.show()

# 9. PAYMENT METHOD ANALYSIS

plt.figure(figsize=(10,5))

sns.barplot(
    x="PaymentMethod",
    y="Churn",
    data=df
)

plt.xticks(rotation=45)

plt.title(
    "Churn by Payment Method"
)

plt.show()

# 10. TENURE VS CHURN

plt.figure(figsize=(8,5))

sns.boxplot(
    x="Churn",
    y="tenure",
    data=df
)

plt.title(
    "Tenure vs Churn"
)

plt.show()

# 11. MONTHLY CHARGES VS CHURN

plt.figure(figsize=(8,5))

sns.boxplot(
    x="Churn",
    y="MonthlyCharges",
    data=df
)

plt.title(
    "Monthly Charges vs Churn"
)

plt.show()

# 12. ENCODE DATA

encoded_df = df.copy()

le = LabelEncoder()

for col in encoded_df.columns:
    if encoded_df[col].dtype == "object":
        encoded_df[col] = le.fit_transform(
            encoded_df[col].astype(str)
        )

# 13. CORRELATION HEATMAP

plt.figure(figsize=(16,10))

sns.heatmap(
    encoded_df.corr(),
    cmap="coolwarm"
)

plt.title(
    "Correlation Heatmap"
)

plt.show()

# 14. FEATURES & TARGET

X = encoded_df.drop(
    ["customerID", "Churn"],
    axis=1
)

y = encoded_df["Churn"]

# 15. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 16. RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# 17. PREDICTIONS

y_pred = model.predict(
    X_test
)

# 18. MODEL EVALUATION

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(
    "Accuracy:",
    round(
        accuracy * 100,
        2
    ),
    "%"
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# 19. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title(
    "Confusion Matrix"
)

plt.show()

# 20. FEATURE IMPORTANCE

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Churn Drivers:\n")

print(
    importance.head(10)
)

# 21. FEATURE IMPORTANCE GRAPH

plt.figure(figsize=(10,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance.head(10)
)

plt.title(
    "Top 10 Churn Drivers"
)

plt.show()

# 22. CHURN PROBABILITY

encoded_df[
    "Churn_Probability"
] = model.predict_proba(
    X
)[:,1]

# 23. HIGH RISK CUSTOMERS

high_risk = encoded_df[
    encoded_df[
        "Churn_Probability"
    ] > 0.70
]

print("\nHigh Risk Customers:",
      len(high_risk))

high_risk.to_csv(
    "High_Risk_Customers.csv",
    index=False
)

# 24. REVENUE RISK SEGMENTATION

risk_revenue = high_risk[
    "MonthlyCharges"
].sum()

print(
    "\nPotential Revenue At Risk: $",
    round(risk_revenue,2)
)

# 25. SAVE DASHBOARD DATA

df.to_csv(
    "Cleaned_Telco_Data.csv",
    index=False
)

print(
    "\nCleaned dataset exported successfully."
)

# 26. FINAL BUSINESS INSIGHTS

print("\n===================================")
print("FINAL BUSINESS INSIGHTS")
print("===================================")

print("""
1. Month-to-Month customers have highest churn.

2. Customers with low tenure are more likely to leave.

3. Higher monthly charges increase churn risk.

4. Electronic Check users churn more frequently.

5. Fiber Optic customers show elevated churn.

6. Retention campaigns should focus on:
   - New customers
   - High monthly bill customers
   - Month-to-month contracts

7. High-risk customers exported to:
   High_Risk_Customers.csv
""")