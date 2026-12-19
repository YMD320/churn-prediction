import pandas as pd

df = pd.read_csv("data/churn.csv")

print("Shape:", df.shape)
print()
print(df.head())
print()
print(df.dtypes)
print()
print(df["Churn"].value_counts())