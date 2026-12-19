import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import load_split, make_prep

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

NAME = "churn-logreg"

X_train, X_test, y_train, y_test = load_split()
pipe = Pipeline([("prep", make_prep(X_train)),
                 ("model", LogisticRegression(C=1, max_iter=1000))])
pipe.fit(X_train, y_train)
auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])

with mlflow.start_run(run_name="logreg-final"):
    mlflow.log_param("C", 1)
    mlflow.log_metric("test_auc", auc)
    mlflow.sklearn.log_model(pipe, "model", registered_model_name=NAME)

client = MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name='{NAME}'"))
client.set_registered_model_alias(NAME, "champion", latest)
print("Registered version:", latest, "AUC:", round(auc, 3))

# Check: alias dwara model load chesi predict cheyyadam
loaded = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
print("Loaded via alias, sample probs:", loaded.predict_proba(X_test.head(3))[:, 1])