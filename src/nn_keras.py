import keras
import numpy as np
from keras import layers
from sklearn.metrics import roc_auc_score
from common import load_split, make_prep

X_train, X_test, y_train, y_test = load_split()

# Preprocessing is fit on TRAIN only (no leakage)
prep = make_prep(X_train)
Xtr = prep.fit_transform(X_train)
Xte = prep.transform(X_test)
if hasattr(Xtr, "toarray"):          # one-hot output can be sparse
    Xtr, Xte = Xtr.toarray(), Xte.toarray()
Xtr, Xte = Xtr.astype("float32"), Xte.astype("float32")

keras.utils.set_random_seed(42)

model = keras.Sequential([
    layers.Input(shape=(Xtr.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(name="auc")],
)

early = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    Xtr, y_train.values,
    validation_split=0.2,     # 20% of TRAIN is held out for early stopping
    epochs=100, batch_size=64,
    callbacks=[early], verbose=2,
)

proba = model.predict(Xte, verbose=0).ravel()
np.save("data/proba_keras.npy", proba)
print()
print("Epochs run:", len(history.history["loss"]))
print("Keras test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))