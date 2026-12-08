# Model Performance Improvements

## Objective

Improve the prediction of short-term options profitability through additional feature engineering, model selection, hyperparameter optimization, and classification threshold optimization.

## Dataset

The prediction dataset contains 1,312,647 eligible option observations. Approximately 23% of observations are profitable, creating a significant class imbalance.

The chronological test set contains 281,131 observations, of which 66,560 are profitable. Predicting every observation as unprofitable produces an accuracy of 76.32%. Therefore, accuracy alone is insufficient for evaluating model performance.

## Methodology

- Chronological training and testing splits
- Forward-chaining validation
- Removal of overlapping exit dates between training and evaluation periods
- Historical and financial feature engineering
- Hyperparameter optimization
- Class imbalance handling
- Classification threshold optimization
- Separate call and put thresholds
- Probability calibration
- Ensemble learning and stacking
- Market-regime analysis
- Time-weighted training

Models evaluated include linear regression, logistic regression, decision trees, Random Forest, Balanced Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost, and neural networks.

## Results

| Metric | Original GB | Historical + Financial GB | Balanced Strategy | Time-Weighted GB |
|---|---:|---:|---:|---:|
| Accuracy | 0.772665 | 0.779010 | 0.778107 | 0.777986 |
| Precision | 0.657062 | 0.762836 | 0.569778 | 0.724564 |
| Recall | 0.083248 | 0.096650 | 0.256340 | 0.100466 |
| F1 | 0.147770 | 0.171563 | 0.353598 | 0.176464 |
| ROC-AUC | 0.703707 | 0.708507 | 0.718977 | 0.705123 |
| PR-AUC | 0.410902 | 0.443585 | 0.412740 | 0.441015 |

PR-AUC is reported using average precision.

## Final Model Candidates

Experiment 26 achieved the highest observed precision and PR-AUC using Gradient Boosting with historical and financial features and retrospective top-3% selection.

Experiment 23 provided a stronger balance between precision and recall using separate classification thresholds for calls and puts.

Experiment 27 improved all six original Gradient Boosting metrics using historical and financial features, time-weighted training, and validation-selected classification thresholds.

## Reproducing the Comparison

From the repository root, run:

```bash
pip install -r requirements.txt
python modeling/30_final_model_comparison.py
```

The consolidated results and comparison graphs are located in `modeling/outputs/final_comparison/`.

Individual experiment scripts are numbered 07 through 29. Selected trained models are retained in `modeling/models/`.

## Limitations

The same test period was examined across multiple experiments, so the reported improvements are exploratory and require evaluation on an independent historical period.

Global top-3% selection is retrospective and differs from using predetermined classification thresholds.

The dataset covers a limited number of companies and trading dates. Neural network training did not fully converge, and the Balanced Random Forest evaluation results were retained without its trained estimator.

Classification performance does not directly establish realized trading profitability.

## Conclusion

Additional feature engineering and classification threshold optimization improved predictive performance over the original Gradient Boosting benchmark. Gradient Boosting remained the strongest overall model family among the evaluated approaches.