
# EXPLORATORY DATA ANALYSIS (EDA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. LOAD DATASET
df = pd.read_csv("data.csv",encoding ="utf-8-sig")

# Clean column names
df.columns = df.columns.str.strip()

print("\n========== DATASET LOADED ==========")
print(df.head())

# 2. DATASET INFORMATION
print("\n========== DATASET INFORMATION ==========")
print("Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

# 3. STATISTICAL ANALYSIS
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# 4. MISSING VALUES
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Missing value percentage
print("\nMissing Value Percentage:")
print((df.isnull().mean() * 100).round(2))

# 5. DUPLICATE VALUES
print("\n========== DUPLICATES ==========")
print("Duplicate Rows:", df.duplicated().sum())

# 6. DATA CLEANING
df = df.drop_duplicates()

# Convert Values column into numeric
df["Values"] = pd.to_numeric(
    df["Values"].astype(str).str.replace(",", ""),
    errors="coerce"
)

# Convert Period into date
df["Period_Date"] = pd.to_datetime(
    df["Period"].astype(str),
    format="%Y.%m",
    errors="coerce"
)

# 7. UNIQUE VALUES
print("\n========== UNIQUE VALUES ==========")

for col in df.columns:
    print(col, ":", df[col].nunique())

# 8. VALUE STATISTICS
print("\n========== VALUE ANALYSIS ==========")
print("Mean:", df["Values"].mean())
print("Median:", df["Values"].median())
print("Minimum:", df["Values"].min())
print("Maximum:", df["Values"].max())
print("Standard Deviation:", df["Values"].std())

print("Zero Values:", (df["Values"] == 0).sum())

# 9. GROUP BY ANALYSIS
print("\n========== DESCRIPTOR ANALYSIS ==========")
print(
    df.groupby("Descriptor")["Values"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\n========== SECTOR ANALYSIS ==========")
print(
    df.groupby("Inst_sector")["Values"]
    .sum()
    .sort_values(ascending=False)
)

# 10. CORRELATION ANALYSIS
numeric_df = df.select_dtypes(include=np.number)

print("\n========== CORRELATION ==========")
print(numeric_df.corr())

# ==========================================
# VISUALIZATIONS
# ==========================================

# 11. HISTOGRAM
plt.figure(figsize=(8, 5))
sns.histplot(df["Values"].dropna(), bins=30, kde=True)
plt.title("Distribution of Values")
plt.xlabel("Values")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("01_distribution.png")
plt.show()

# 12. BOX PLOT
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Values"])
plt.title("Box Plot of Values")
plt.tight_layout()
plt.savefig("02_boxplot.png")
plt.show()

# 13. TOP 10 DESCRIPTORS
top_descriptors = (
    df.groupby("Descriptor")["Values"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))
top_descriptors.sort_values().plot(kind="barh")
plt.title("Top 10 Descriptors by Total Value")
plt.xlabel("Total Values")
plt.tight_layout()
plt.savefig("03_top_descriptors.png")
plt.show()

# 14. SECTOR-WISE ANALYSIS
sector_values = df.groupby("Inst_sector")["Values"].sum()

plt.figure(figsize=(10, 6))
sector_values.plot(kind="bar")
plt.title("Sector-wise Value Analysis")
plt.xlabel("Institution Sector")
plt.ylabel("Total Values")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("04_sector_analysis.png")
plt.show()

# 15. PERIOD-WISE TREND
if df["Period_Date"].notna().any():
    period_values = (
        df.groupby("Period_Date")["Values"]
        .sum()
        .sort_index()
    )

    plt.figure(figsize=(10, 5))
    period_values.plot(marker="o")
    plt.title("Period-wise Value Trend")
    plt.xlabel("Period")
    plt.ylabel("Total Values")
    plt.tight_layout()
    plt.savefig("05_period_trend.png")
    plt.show()

# 16. SAVE CLEANED DATA
df.to_csv("cleaned_data.csv", index=False)

print("\n========== EDA COMPLETED ==========")
print("Cleaned dataset saved successfully!")
print("EDA visualizations saved successfully!")