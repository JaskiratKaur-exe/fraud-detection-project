# Mobile Financial Transaction Fraud Detection Using Machine Learning

## Overview
This project builds a machine learning system that detects fraudulent mobile money transactions. Seven models were trained and compared, and the final model (a tuned XGBoost classifier) checks a new transaction using only information available **before** the money moves, then returns a prediction (FRAUD / LEGITIMATE), a fraud probability and a risk level (LOW / MEDIUM / HIGH). The project also estimates the model's financial impact under three hypothetical business scenarios.

## Dataset
- Source: a sample of the PaySim synthetic mobile money dataset (provided by the college)
- Size: 11,142 rows × 10 columns
- Fraud: 1,142 fraud vs 10,000 legitimate transactions (10.25% fraud)
- Fraud occurs only in TRANSFER (564) and CASH_OUT (578) transactions
- Note: the data is synthetic and rebalanced (see Limitations)

## Project Structure
```
fraud-detection-project/
├── data/raw/fraud_dataset.csv      # original dataset
├── notebooks/fraud_detection.ipynb # full analysis: EDA → models → evaluation → money
├── models/fraud_model.joblib       # saved final model (XGBoost + preprocessing)
├── src/predict.py                  # command-line fraud checker
├── reports/                        # result tables (CSV)
├── reports/figures/                # all charts (PNG)
├── requirements.txt
└── README.md
```

## Setup (Windows)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Tested with Python 3.14.3.

## How to Run
**Notebook:** open `notebooks/fraud_detection.ipynb` in VS Code, select the `venv` kernel, click **Run All**.

**Web page:** `streamlit run app/app.py`, then open http://localhost:8501

**Fraud checker (one transaction):**
```powershell
python src/predict.py --type TRANSFER --amount 181 --oldbalanceOrg 181 --oldbalanceDest 0
```
Example output:
```
Model:             XGBoost (tuned)
Prediction:        FRAUD
Fraud probability: 0.9997
Risk level:        HIGH
```
Risk levels: LOW (< 0.2), MEDIUM (0.2 – 0.5), HIGH (≥ 0.5). Invalid inputs (e.g. negative amounts, unknown types) return a clear error message.

## Models Compared
1. Dummy Classifier (baseline – always predicts "legitimate")
2. Logistic Regression
3. Decision Tree (no depth limit)
4. Decision Tree (max depth 5)
5. Random Forest
6. Support Vector Machine (RBF kernel)
7. XGBoost

All models used class weights to handle class imbalance, and were compared on a stratified validation set using precision, recall, F1, ROC-AUC and PR-AUC (main metric).

## Final Model and Results (test set)
- Final model: XGBoost (tuned with RandomizedSearchCV and 5-fold cross-validation: 500 trees, max depth 6, learning rate 0.1, subsample 0.8)
- Threshold: 0.5
- Precision 100.00% · Recall 98.25% · F1 99.12% · PR-AUC 98.96%
- Caught 224 of 228 frauds, 0 false alarms (out of 2,001 legitimate transactions)
- Why XGBoost: same fraud-catching results as Random Forest, slightly higher and steadier cross-validation score (PR-AUC 0.9974), and about 14× faster predictions

## Key Findings
- All fraud occurred in TRANSFER and CASH_OUT transactions; these make up about 30% of transactions but 100% of fraud.
- The most important features were two engineered ones: `amount_to_balance_ratio` and `amount_ge_balance` (whether the customer sends their whole balance).
- Leakage test: adding post-transaction balance columns did not improve Random Forest or XGBoost, so the final model uses only information known before the transaction.
- The model stopped about 99% of fraud money on the test set. Under hypothetical assumptions, estimated savings were about 117–234 million units (conservative to optimistic scenarios).
- Missing one fraud cost about 70 times more than one false alarm (moderate scenario), so a low-to-middle threshold is preferred.

## Limitations
- The data is synthetic (PaySim), not real bank data.
- The dataset is rebalanced (10.25% fraud, and about 53% of the money is fraud), so real-world performance and money figures would be much lower.
- The simulator has quirks (e.g. many zero balances, legitimate transactions only in the first 7 hours), so the `step` column was dropped and results may be optimistic.
- The model relies on the "whole balance is sent" pattern: a TRANSFER of only half the balance received a fraud probability of just 0.3%, and the 4 missed frauds did not follow this pattern.
- No device, location or account-history information was available; a real system would need these.

## Author
Jaskirat Kaur Dhiman, 2026