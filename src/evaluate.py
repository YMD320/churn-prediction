import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from common import load_split, make_prep


X_train, X_test, y_train, y_test = load_split()

pipe = Pipeline([
    ("prep", make_prep(X_train)),
    ("model", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]   # churn probability
np.save("data/proba_logreg.npy", proba)

print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print()

# Assumed business numbers (replace with real ones): 
VALUE_SAVED = 100   # value of keeping a churner (assumes the offer works)
OFFER_COST = 10     # cost of making an offer to one customer

print("thr   TP   FP   FN   recall precision  net_value")
for thr in (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    net = tp * VALUE_SAVED - (tp + fp) * OFFER_COST
    print(f"{thr:<5} {tp:4} {fp:4} {fn:4}   {recall:.2f}   {precision:.2f}   {net:8}")