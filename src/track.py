import numpy as np
import mlflow
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score
from common import load_split, make_prep

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

X_train, X_test, y_train, y_test = load_split()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def test_metrics(proba):
    pred = (proba >= 0.5).astype(int)
    return {
        "test_auc": float(roc_auc_score(y_test, proba)),
        "test_recall": float(recall_score(y_test, pred)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
    }


# 1. Logistic regression, trained live with different regularization strengths
for C in (0.01, 0.1, 1, 10):
    with mlflow.start_run(run_name=f"logreg_C{C}"):
        pipe = Pipeline([
            ("prep", make_prep(X_train)),
            ("model", LogisticRegression(C=C, max_iter=1000)),
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]

        mlflow.log_params({"model": "logistic_regression", "C": C})
        mlflow.log_metric("cv_auc", float(cv_auc))
        mlflow.log_metrics(test_metrics(proba))
        print(f"logreg C={C}: cv_auc={cv_auc:.3f}")

# 2. Neural networks, logged from predictions saved in the earlier steps
nets = {
    "keras": ("data/proba_keras.npy", {"model": "keras_mlp", "layers": "64-32", "dropout": 0.3, "optimizer": "adam", "patience": 10}),
    "pytorch": ("data/proba_torch.npy", {"model": "pytorch_mlp", "layers": "64-32", "dropout": 0.3, "optimizer": "adam", "patience": 10}),
}
for name, (path, params) in nets.items():
    with mlflow.start_run(run_name=name):
        proba = np.load(path)
        mlflow.log_params(params)
        mlflow.set_tag("source", "saved predictions")
        mlflow.log_metrics(test_metrics(proba))
        mlflow.log_artifact(path)
        print(f"{name}: logged")

print("Done. Open the UI with:  python -m mlflow ui --backend-store-uri sqlite:///mlflow.db")