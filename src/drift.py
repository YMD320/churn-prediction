import numpy as np
from scipy.stats import ks_2samp
from common import load_split

COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    r = np.histogram(ref, edges)[0] / len(ref)
    n = np.histogram(new, edges)[0] / len(new)
    r = np.clip(r, 1e-4, None)
    n = np.clip(n, 1e-4, None)
    return np.sum((n - r) * np.log(n / r))

def check(ref_df, new_df, title):
    print(title)
    retrain = False
    for c in COLS:
        p = psi(ref_df[c], new_df[c])
        ks_p = ks_2samp(ref_df[c], new_df[c]).pvalue
        flag = "DRIFT" if p > 0.2 else "ok"
        print(f"  {c:15s} PSI={p:.3f}  KS p={ks_p:.4f}  {flag}")
        retrain = retrain or p > 0.2
    print("  -> RETRAIN" if retrain else "  -> no retraining needed")
    print()

X_train, X_test, y_train, y_test = load_split()

check(X_train, X_test, "Train vs Test (should be stable)")

# SIMULATED drift: asli kotta data ledu, anduke manam marchi chustunnam
new = X_test.copy()
new["MonthlyCharges"] = new["MonthlyCharges"] * 1.3
new["tenure"] = new["tenure"] * 0.6
check(X_train, new, "Train vs Simulated new data")