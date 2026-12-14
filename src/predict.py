"""
predict.py - Fraud checker for mobile money transactions.

Usage example:
    python src/predict.py --type TRANSFER --amount 181 --oldbalanceOrg 181 --oldbalanceDest 0
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fraud_model.joblib"
ALLOWED_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
REQUIRED = ["type", "amount", "oldbalanceOrg", "oldbalanceDest"]

package = joblib.load(MODEL_PATH)


def validate(transaction):
    for key in REQUIRED:
        if key not in transaction:
            raise ValueError(f"Missing field: {key}")
    if transaction["type"] not in ALLOWED_TYPES:
        raise ValueError(f"Unknown type: {transaction['type']}")
    for key in ["amount", "oldbalanceOrg", "oldbalanceDest"]:
        if not isinstance(transaction[key], (int, float)):
            raise ValueError(f"{key} must be a number")
        if transaction[key] < 0:
            raise ValueError(f"{key} cannot be negative")
    if transaction["amount"] == 0:
        raise ValueError("amount must be greater than 0")


def build_features(transaction):
    row = pd.DataFrame([transaction])
    row["amount_ge_balance"] = (row["amount"] >= row["oldbalanceOrg"]).astype(int)
    row["orig_zero_balance"] = (row["oldbalanceOrg"] == 0).astype(int)
    row["amount_to_balance_ratio"] = row["amount"] / (row["oldbalanceOrg"] + 1)
    return row[package["features"]]


def risk_level(probability):
    if probability >= 0.5:
        return "HIGH"
    elif probability >= 0.2:
        return "MEDIUM"
    else:
        return "LOW"


def predict_transaction(transaction):
    validate(transaction)
    row = build_features(transaction)
    probability = float(package["model"].predict_proba(row)[0, 1])
    is_fraud = probability >= package["threshold"]
    return {
        "prediction": "FRAUD" if is_fraud else "LEGITIMATE",
        "fraud_probability": round(probability, 4),
        "risk_level": risk_level(probability),
    }


def main():
    parser = argparse.ArgumentParser(description="Check one mobile money transaction for fraud.")
    parser.add_argument("--type", required=True, choices=ALLOWED_TYPES)
    parser.add_argument("--amount", required=True, type=float)
    parser.add_argument("--oldbalanceOrg", required=True, type=float)
    parser.add_argument("--oldbalanceDest", required=True, type=float)
    args = parser.parse_args()

    transaction = {
        "type": args.type,
        "amount": args.amount,
        "oldbalanceOrg": args.oldbalanceOrg,
        "oldbalanceDest": args.oldbalanceDest,
    }

    try:
        result = predict_transaction(transaction)
        print(f"Model:             {package['model_name']}")
        print(f"Prediction:        {result['prediction']}")
        print(f"Fraud probability: {result['fraud_probability']}")
        print(f"Risk level:        {result['risk_level']}")
    except ValueError as error:
        print("Input error:", error)


if __name__ == "__main__":
    main()