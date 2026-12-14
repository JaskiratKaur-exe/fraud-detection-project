import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from predict import predict_transaction, ALLOWED_TYPES, package

st.set_page_config(page_title="Fraud Detection", page_icon="🔍")

st.title("🔍 Mobile Transaction Fraud Checker")
st.write("Enter the details of a transaction. The model checks it **before** the money moves.")

with st.form("transaction_form"):
    tx_type = st.selectbox("Transaction type", ALLOWED_TYPES)
    amount = st.number_input("Amount", min_value=0.0, value=1000.0, step=100.0)
    old_org = st.number_input("Sender's balance before the transaction", min_value=0.0, value=5000.0, step=100.0)
    old_dest = st.number_input("Receiver's balance before the transaction", min_value=0.0, value=0.0, step=100.0)
    submitted = st.form_submit_button("Check transaction")

if submitted:
    try:
        result = predict_transaction({
            "type": tx_type,
            "amount": amount,
            "oldbalanceOrg": old_org,
            "oldbalanceDest": old_dest,
        })
        if result["prediction"] == "FRAUD":
            st.error(f"🚨 FRAUD (risk level: {result['risk_level']})")
        else:
            st.success(f"✅ LEGITIMATE (risk level: {result['risk_level']})")
        st.metric("Fraud probability", f"{result['fraud_probability'] * 100:.2f}%")
        st.progress(result["fraud_probability"])
    except ValueError as error:
        st.warning(f"Input error: {error}")

st.caption(
    f"Model: {package['model_name']} · threshold {package['threshold']} · "
    "trained on synthetic PaySim data. Student project, not a real banking system."
)