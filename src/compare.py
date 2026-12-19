import numpy as np
from sklearn.metrics import roc_auc_score
from common import load_split

_, _, _, y_test = load_split()
y = y_test.values

preds = {
    "LogReg": np.load("data/proba_logreg.npy"),
    "Keras": np.load("data/proba_keras.npy"),
    "PyTorch": np.load("data/proba_torch.npy"),
}

rng = np.random.default_rng(42)
n, B = len(y), 1000
aucs = {name: [] for name in preds}

for _ in range(B):
    idx = rng.integers(0, n, n)          # resample test customers with replacement
    if y[idx].min() == y[idx].max():     # need both classes to compute AUC
        continue
    for name, p in preds.items():
        aucs[name].append(roc_auc_score(y[idx], p[idx]))

for name, p in preds.items():
    lo, hi = np.percentile(aucs[name], [2.5, 97.5])
    print(f"{name:8} AUC {roc_auc_score(y, p):.3f}   95% CI [{lo:.3f}, {hi:.3f}]")

print()
for a, b in [("Keras", "LogReg"), ("PyTorch", "LogReg"), ("Keras", "PyTorch")]:
    diff = np.array(aucs[a]) - np.array(aucs[b])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    verdict = "no clear difference" if lo <= 0 <= hi else "significant difference"
    print(f"{a} - {b}: mean {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  -> {verdict}")