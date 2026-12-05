# Machine Learning and Model Evaluation

Trains Logistic Regression and Random Forest to predict whether buying an option and holding it
three trading days is profitable (`profitable = 1`).

## Prerequisites
1. `option_features` is filled (database/feature_engineering).
2. Person 2 has filled `prediction_dataset` (`python database/integrate_prediction_dataset.py --write`).

## Run order (from the repository root)
```bash
python modeling/01_validate_dataset.py     # validate data, labels, class balance, leakage, split design
python modeling/02_train_models.py         # tune + train both models (use --quick to test first)
python modeling/03_evaluate_models.py      # accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC
python modeling/04_feature_importance.py   # which features and feature groups matter
```
The first script downloads the dataset from Neon (read-only) to `modeling/data/modeling_dataset.csv`
(not committed). Later scripts reuse that file; delete it to download again.

## Design
- **Split:** chronological by entry date. The last 20% of dates are the test set. Training rows
  whose 3-day outcome would extend into the test period are removed (purged), so no future
  information leaks into training.
- **Tuning:** forward-chaining cross-validation (train on earlier dates, validate on the next block),
  scored by PR-AUC because only about 23% of trades are profitable.
- **Preprocessing:** median imputation with "was missing" flags, scaling for Logistic Regression,
  log(1 + x) for skewed liquidity columns. All fitted on training data only (inside a Pipeline).
- **Imbalance:** balanced class weights; reported with a do-nothing baseline.
- **Metrics:** accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC.
- **Feature importance:** Logistic Regression coefficients, Random Forest importance, and grouped
  permutation importance for IV, Greeks, liquidity, VIX, EPU, GPR and interest rates.

## Limitations
- There are only about 64 trading dates, so VIX, EPU, GPR and interest rates take few distinct values.
- Rows from the same contract on consecutive days overlap, so they are not independent.
- Returns are theoretical (no costs or slippage), and results describe this period only.
