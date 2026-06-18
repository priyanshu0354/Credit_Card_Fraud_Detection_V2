import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)


from src.database.database import (
    create_database,
    save_transaction
)

create_database()

import streamlit as st
import sys
import os


import sqlite3
import pandas as pd

def load_transactions():

    connection = sqlite3.connect(
        "Database/transactions.db"
    )

    data = pd.read_sql_query(
        "SELECT * FROM transactions",
        connection
    )

    connection.close()

    return data


st.divider()

st.header("📊 Fraud Monitoring Dashboard")


transactions = load_transactions()


if len(transactions) > 0:


    total_transactions = len(
        transactions
    )


    fraud_transactions = len(
        transactions[
            transactions["prediction"]
            ==
            "Fraudulent Transaction"
        ]
    )


    normal_transactions = (
        total_transactions -
        fraud_transactions
    )


    fraud_percentage = round(
        (fraud_transactions / total_transactions) * 100,
        2
    )



    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Total Transactions",
            total_transactions
        )


    with col2:

        st.metric(
            "Fraud Cases",
            fraud_transactions
        )


    with col3:

        st.metric(
            "Fraud Rate",
            f"{fraud_percentage}%"
        )



    st.subheader(
        "Transaction History"
    )


    st.dataframe(
        transactions
    )

    csv = transactions.to_csv(
    index=False
    )


    st.download_button(
    label="📥 Download Transaction Report",
    data=csv,
    file_name="fraud_transaction_report.csv",
    mime="text/csv"
    )


else:

    st.info(
        "No transactions available yet"
    )    


# Add project path

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)


from src.prediction.predict import predict_transaction



# Page Configuration

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)



st.title("💳 Credit Card Fraud Detection System")

st.markdown(
    """
    ### AI-Based Transaction Risk Analysis

    This system uses Machine Learning to analyze
    transaction patterns and identify potential fraud.
    """
)

st.write(
    "Enter transaction details to check fraud risk"
)



# User Inputs


amount = st.number_input(
    "Transaction Amount",
    min_value=0,
    value=5000
)



transaction_type = st.selectbox(
    "Transaction Type",
    [
        "Online",
        "POS",
        "ATM",
        "Bank Transfer"
    ]
)



merchant_category = st.selectbox(
    "Merchant Category",
    [
        "Shopping",
        "Food",
        "Travel",
        "Electronics",
        "Healthcare"
    ]
)



location = st.selectbox(
    "Location",
    [
        "Domestic",
        "International"
    ]
)



device_type = st.selectbox(
    "Device Type",
    [
        "Mobile",
        "Laptop",
        "ATM",
        "POS Machine"
    ]
)



transaction_hour = st.slider(
    "Transaction Hour",
    0,
    23,
    12
)



transactions_today = st.number_input(
    "Number of Transactions Today",
    min_value=1,
    value=3
)



average_amount = st.number_input(
    "Average Transaction Amount",
    min_value=0,
    value=3000
)



account_age = st.number_input(
    "Account Age (Months)",
    min_value=1,
    value=24
)



previous_fraud = st.selectbox(
    "Previous Fraud History",
    [
        0,
        1
    ]
)



# Prediction Button

if st.button("🔍 Analyze Transaction"):


    user_data = {

        "amount": amount,
        "transaction_type": transaction_type,
        "merchant_category": merchant_category,
        "location": location,
        "device_type": device_type,
        "transaction_hour": transaction_hour,
        "transactions_today": transactions_today,
        "average_amount": average_amount,
        "account_age": account_age,
        "previous_fraud": previous_fraud

    }

        


    # Input Validation
    if amount <= 0:

        st.warning(
            "Please enter a valid transaction amount."
        )

        st.stop()



    result, probability = predict_transaction(
        user_data
    )

    result, probability = predict_transaction(
        user_data
    )

    transaction_record = {

    "amount": amount,

    "transaction_type": transaction_type,

    "merchant_category": merchant_category,

    "location": location,

    "device_type": device_type,

    "prediction": result,

    "fraud_probability": float(probability)

    }


    save_transaction(
    transaction_record
    )


    risk_percentage = round(
        probability * 100,
        2
    )


    st.subheader("Prediction Result")


    if probability >= 0.75:

        st.error("🚨 High Fraud Risk")


    elif probability >= 0.40:

        st.warning("⚠️ Medium Fraud Risk")


    else:

        st.success("✅ Low Fraud Risk")


    st.write(
        "Transaction Status:",
        result
    )


    if probability >= 0.75:

        st.write(
        "🔴 High Risk: Transaction shows strong fraud indicators."
    )


    elif probability >= 0.40:

        st.write(
        "🟡 Medium Risk: Transaction requires additional verification."
    )


    else:

        st.write(
        "🟢 Low Risk: Transaction appears normal."
    )

    st.progress(
       float(probability)
    )

    