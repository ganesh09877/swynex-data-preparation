import pandas as pd

# Load original dataset
df = pd.read_csv("data.csv")

print("ORIGINAL DATASET")
print(df.head())

#  Check dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Clean column names
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")

# Remove unnecessary spaces
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Replace empty cells with missing values
df = df.replace(r"^\s*$", pd.NA, regex=True)

# Remove completely empty rows
df = df.dropna(how="all")

#  Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove only exact duplicate rows
df = df.drop_duplicates()

#  Convert Period into date format
if "Period" in df.columns:
    df["Period"] = pd.to_datetime(
        df["Period"].astype("string"),
        format="%Y.%m",
        errors="coerce"
    )

#  Convert Values into numeric format
if "Values" in df.columns:
    df["Values"] = pd.to_numeric(
        df["Values"].astype("string").str.replace(",", ""),
        errors="coerce"
    )

#  Check final dataset
print("\nCLEANED DATASET")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Data Types:")
print(df.dtypes)

# Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

#  Save missing values report
df.isnull().sum().to_csv("missing_values_report.csv")

print("\nDATA CLEANING COMPLETED!")