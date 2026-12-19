import pandas as pd

df = pd.read_csv("data/churn.csv")

# 1. TotalCharges is text, convert to number (blank text becomes NaN)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing = df[df["TotalCharges"].isna()]
print("Rows with missing TotalCharges:", len(missing))
print(missing[["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])

# 2. These are new customers (tenure 0), so total charges so far = 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 3. Target column: Yes/No -> 1/0
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# 4. customerID is just a label, not useful for prediction
df = df.drop(columns=["customerID"])

# 5. Quick checks
print()
print("Missing values left:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Churn rate:", round(df["Churn"].mean(), 3))

# 6. First insight: churn rate by contract type
print()
print(df.groupby("Contract")["Churn"].mean().round(3))

df.to_csv("data/clean.csv", index=False)
print()
print("Saved data/clean.csv", df.shape)