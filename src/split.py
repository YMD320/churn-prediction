import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/clean.csv")

X = df.drop(columns=["Churn"])   # features (inputs)
y = df["Churn"]                  # target (what to predict)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train:", X_train.shape, " Test:", X_test.shape)
print("Churn rate train:", round(y_train.mean(), 3))
print("Churn rate test: ", round(y_test.mean(), 3))