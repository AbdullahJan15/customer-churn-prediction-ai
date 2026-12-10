# Customer Churn Prediction — Project Report

## Abstract
This project trains supervised machine-learning classifiers to estimate whether a customer in the IBM Telco sample dataset belongs to the churn class. It demonstrates data validation, preprocessing, model comparison, held-out evaluation, and packaging a prediction pipeline for a Streamlit application.

## Dataset
- Records: 7,043
- Columns: 21
- Target: `Churn` (`Yes` / `No`)
- No duplicate customer IDs were found.
- 11 blank `TotalCharges` values were detected and handled by the numeric imputation pipeline.
- Target counts: 5,174 non-churn and 1,869 churn.

## Methodology
`customerID` was excluded as an identifier. Numeric features are median-imputed and standardized. Categorical features are imputed with the most frequent value and one-hot encoded. Preprocessing is fitted only on the training partition inside an sklearn Pipeline to avoid leakage.

A stratified split created 70% training, 15% validation, and 15% test partitions (4,930 / 1,056 / 1,057 rows). Four classifiers were compared on validation ROC-AUC. The test set was used once for final evaluation after selecting the model.

## Validation model comparison
| model               |   validation_roc_auc |   validation_accuracy |   validation_precision |   validation_recall |   validation_f1 |
|:--------------------|---------------------:|----------------------:|-----------------------:|--------------------:|----------------:|
| Gradient Boosting   |             0.847703 |              0.801136 |               0.65625  |            0.525    |        0.583333 |
| Logistic Regression |             0.844677 |              0.739583 |               0.505543 |            0.814286 |        0.623803 |
| Random Forest       |             0.830405 |              0.777462 |               0.570093 |            0.653571 |        0.608985 |
| Extra Trees         |             0.819769 |              0.766098 |               0.544959 |            0.714286 |        0.618238 |

## Selected model and held-out test results
- Selected model: Gradient Boosting
- Selection criterion: validation ROC-AUC
- Accuracy: 0.7900
- Precision: 0.6439
- Recall: 0.4698
- F1-score: 0.5432
- ROC-AUC: 0.8343

## Interpretation
The held-out ROC-AUC indicates useful ranking ability on this sample, but recall at the default 0.50 threshold is modest. The model therefore misses a meaningful share of actual churn cases. Threshold selection should be based on an explicitly chosen business cost trade-off and checked on validation data, not selected by looking repeatedly at the test set.

## Limitations
1. This is a public educational sample from a fictional telecom provider, not a production customer database.
2. The data are cross-sectional; a stratified random split is used rather than a time-based evaluation.
3. Predictions are associations, not causal explanations.
4. Performance can change on new populations or over time.
5. Fairness, privacy, calibration, drift monitoring, and operational validation would be required before any real deployment.
6. A probability estimate is uncertain and must not be treated as a guarantee about an individual customer.

## Reproduction
Install dependencies with `pip install -r requirements.txt`, then run `python -m src.train`. Launch the app with `streamlit run app.py`.

## Deliverables
- `app.py`: Streamlit user interface
- `src/train.py`: preprocessing, training, comparison, evaluation, and artifact creation
- `src/download_data.py`: optional dataset downloader
- `artifacts/churn_pipeline.joblib`: fitted preprocessing + classifier pipeline
- `artifacts/feature_schema.json`: input form schema
- `reports/`: model metrics, classification report, plots, and dataset validation
