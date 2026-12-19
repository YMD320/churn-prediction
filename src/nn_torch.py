import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from common import load_split, make_prep

X_train, X_test, y_train, y_test = load_split()

# Preprocessing fit on TRAIN only (no leakage)
prep = make_prep(X_train)
Xtr = prep.fit_transform(X_train)
Xte = prep.transform(X_test)
if hasattr(Xtr, "toarray"):
    Xtr, Xte = Xtr.toarray(), Xte.toarray()

torch.manual_seed(42)

# Same validation split as Keras: last 20% of the training data
n_val = int(len(Xtr) * 0.2)
split = len(Xtr) - n_val

def to_t(a):
    return torch.tensor(a, dtype=torch.float32)

Xt, Xv = to_t(Xtr[:split]), to_t(Xtr[split:])
yt = to_t(y_train.values[:split]).unsqueeze(1)
yv = to_t(y_train.values[split:]).unsqueeze(1)
Xte_t = to_t(Xte)

model = nn.Sequential(
    nn.Linear(Xt.shape[1], 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(32, 1),            # no sigmoid here, the loss applies it
)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters())

best_val, best_state, wait = float("inf"), None, 0

for epoch in range(1, 101):
    model.train()
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 64):
        idx = perm[i:i + 64]
        optimizer.zero_grad()
        loss = loss_fn(model(Xt[idx]), yt[idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(Xv), yv).item()
    print(f"epoch {epoch:3}  val_loss {val_loss:.4f}")

    if val_loss < best_val:
        best_val, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
    else:
        wait += 1
        if wait >= 10:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    proba = torch.sigmoid(model(Xte_t)).squeeze(1).numpy()

np.save("data/proba_torch.npy", proba)
print()
print("Epochs run:", epoch)
print("PyTorch test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))