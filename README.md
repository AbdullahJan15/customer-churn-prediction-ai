# Customer Churn Prediction

An end-to-end educational machine-learning project using the IBM Telco Customer Churn sample dataset.

## What it does
- Downloads and verifies the public IBM sample CSV.
- Cleans and explores the data.
- Compares Logistic Regression, Random Forest, Extra Trees, and Gradient Boosting.
- Selects a model using validation ROC-AUC, then evaluates it once on a held-out test set.
- Saves the fitted preprocessing/model pipeline, metrics, plots, and feature schema.
- Provides a Streamlit interface for individual customer predictions.

> **Important:** This is a learning/demo project. The dataset represents a fictional telecom company and is a cross-sectional sample. Predictions are not evidence of causation, and this model is not validated for real business decisions or real customers.

## 1. Setup

Python 3.13 is configured for the hosted app; use a compatible Python version locally.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Dataset

The supplied `data/raw/Telco-Customer-Churn.csv` file is included in this package. It contains 7,043 rows and 21 columns. If you want to fetch a fresh copy, review the source URL and checksum in `src/download_data.py` before running the downloader.

Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d

## 3. Train and evaluate

```bash
python -m src.train
```

Outputs:
- `artifacts/churn_pipeline.joblib` — complete fitted preprocessing + model pipeline
- `artifacts/feature_schema.json` — fields used by the app
- `reports/model_comparison.csv` — validation scores
- `reports/test_metrics.json` and `reports/classification_report.txt`
- `reports/confusion_matrix.png`, `reports/roc_curve.png`
- `reports/churn_distribution.png`, `reports/monthly_charges_by_churn.png`

The split is stratified into train/validation/test partitions. The validation set selects the model; the test set is reserved for final evaluation. ROC-AUC is the selection metric. Also inspect precision, recall, F1, and the confusion matrix because churn classes are imbalanced.

## 4. Run the web app

```bash
streamlit run app.py
```

Train the model before starting the app. Enter a hypothetical customer profile and click **Predict churn**.

## Project structure

```text
customer_churn_prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   └── train.py
├── data/raw/              # downloaded dataset (not committed)
├── artifacts/             # trained model + schema (must be committed for hosting)
└── reports/               # generated metrics/plots
```

## Interpretation and limitations
- Churn is an association/prediction task, not a causal explanation.
- There are no dated monthly snapshots for temporal validation; this project uses a stratified random split.
- A predicted probability is not a guarantee that a customer will leave.
- Before any real deployment, validate on representative, current, lawfully obtained data, assess fairness and privacy, and monitor performance.

## Data source and known cleaning issue
The IBM sample contains 7,043 records and 21 columns. `TotalCharges` is stored as text; blank values are converted to numeric missing values and handled by the numeric median-imputation step in the fitted preprocessing pipeline. `customerID` is excluded because it is an identifier, not a useful generalizable predictor.


## 5. Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload the project files.
2. **Include** `app.py`, `requirements.txt`, `runtime.txt`, `.streamlit/config.toml`, and both files in `artifacts/`. The `.gitignore` is configured to keep the model and schema while excluding the dataset and generated reports.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
5. Deploy and wait for the build to finish. Open the app URL and test a sample profile.

The app cannot be published until a GitHub repository and a Streamlit Community Cloud account are authorized by the project owner. Never put passwords, access tokens, or private keys in the repository.
