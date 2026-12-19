# Customer Churn Prediction

Predict which telecom customers are likely to leave, compare classical ML with neural networks, and track experiments with MLflow.

**Dataset:** Telco Customer Churn (IBM), 7,043 customers, 20 features. About 26.5% of customers churned.

## What I built
- Cleaning and a stratified 80/20 train/test split (`random_state=42`)
- Baselines: Dummy, Logistic Regression, Random Forest (5-fold cross-validation on train)
- The same neural network in **Keras** and **PyTorch** (Dense 64 -> Dropout 0.3 -> Dense 32 -> Dropout 0.3 -> sigmoid, Adam, early stopping)
- Paired bootstrap confidence intervals to compare models
- Threshold selection with a cost model
- **MLflow** experiment tracking and model registry
- A simple data drift check (PSI and KS test)

## Results

**Cross-validation on the training set**

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Dummy | 0.735 | 0.000 | 0.500 |
| Logistic Regression | 0.802 | 0.543 | 0.846 |
| Random Forest | 0.784 | 0.474 | 0.820 |

The dummy model gets 73.5% accuracy by always predicting "no churn", which is why accuracy alone is misleading on this data.

**Test set (1,409 customers)**

| Model | ROC-AUC | 95% CI (bootstrap, 1000 resamples) |
|---|---|---|
| Logistic Regression | 0.842 | [0.819, 0.863] |
| Keras MLP | 0.843 | [0.820, 0.863] |
| PyTorch MLP | 0.839 | [0.816, 0.859] |

Paired AUC differences against logistic regression:
- Keras minus LogReg: +0.0006, CI [-0.0039, +0.0045], no clear difference
- PyTorch minus LogReg: -0.0034, CI [-0.0066, -0.0003], slightly lower, practically negligible

**Conclusion:** the neural networks did not beat logistic regression on this small tabular dataset. I kept logistic regression because it is simpler, faster and easier to explain.

## Threshold choice
At the default 0.5 threshold, recall is 0.56 and precision is 0.66. Lowering the threshold catches more churners but contacts more people who would have stayed. With an **assumed** cost model (value saved 100, offer cost 10, 30% of offers succeed), the best threshold is around 0.4. These costs are assumptions, not real business data, so the right threshold depends on real costs.

## Experiment tracking and registry
MLflow logs parameters, metrics and models for every run (four Logistic Regression runs with different `C`, plus the Keras and PyTorch results). The final Logistic Regression pipeline (preprocessing plus model) is registered as `churn-logreg` with a `champion` alias.

## Drift check
`src/drift.py` compares feature distributions with the training data using PSI and a KS test. Train versus test was stable (PSI below 0.02). I also **simulated** drift by shifting `tenure` and `MonthlyCharges`; PSI rose above 1 and the check flagged retraining at the 0.2 threshold. The simulated data is not real production data.

## Limitations
- The bootstrap resamples only the test set. It does not capture training randomness such as different seeds.
- The cost model for the threshold is assumed.
- Drift was tested on simulated data, and `TotalCharges` was not shifted in the simulation.
- Keras and PyTorch results in MLflow were logged from saved predictions, not from live training runs.
- Single dataset, no deployment or serving layer.

## Project structure
```
src/clean.py        clean data
src/split.py        train/test split
src/common.py       shared split and preprocessing
src/baselines.py    cross-validated baselines
src/evaluate.py     Logistic Regression test evaluation, thresholds
src/nn_keras.py     Keras model
src/nn_torch.py     PyTorch model
src/compare.py      bootstrap comparison
src/track.py        MLflow tracking
src/register.py     MLflow model registry
src/drift.py        PSI and KS drift check
```

## How to run
Download the Telco Customer Churn CSV and save it as `data/churn.csv`. Then:
```
pip install -r requirements.txt
python src/clean.py
python src/evaluate.py
python src/nn_keras.py
python src/nn_torch.py
python src/compare.py
python src/track.py
python src/register.py
python src/drift.py
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --workers 1
```