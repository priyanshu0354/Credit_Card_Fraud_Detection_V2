import pandas as pd
import random
import numpy as np


np.random.seed(42)


rows = 20000


data = []


transaction_types = [
    "Online",
    "POS",
    "ATM",
    "Bank Transfer"
]


merchant_categories = [
    "Shopping",
    "Food",
    "Travel",
    "Electronics",
    "Healthcare"
]


locations = [
    "Domestic",
    "International"
]


devices = [
    "Mobile",
    "Laptop",
    "ATM",
    "POS Machine"
]



for i in range(rows):

    amount = np.random.randint(100, 100000)

    transaction_type = random.choice(transaction_types)

    merchant = random.choice(merchant_categories)

    location = random.choice(locations)

    device = random.choice(devices)

    transaction_hour = np.random.randint(0,24)

    transactions_today = np.random.randint(1,20)

    avg_amount = np.random.randint(100,50000)

    account_age = np.random.randint(1,120)

    previous_fraud = random.choice([0,1])


    # Fraud logic (realistic pattern)
    fraud_score = 0


    if amount > 50000:
        fraud_score += 1

    if location == "International":
        fraud_score += 1

    if transactions_today > 10:
        fraud_score += 1

    if previous_fraud == 1:
        fraud_score += 2

    if device == "Mobile" and transaction_hour < 5:
        fraud_score += 1



    fraud = 1 if fraud_score >= 3 else 0



    data.append([
        amount,
        transaction_type,
        merchant,
        location,
        device,
        transaction_hour,
        transactions_today,
        avg_amount,
        account_age,
        previous_fraud,
        fraud
    ])




columns = [
    "amount",
    "transaction_type",
    "merchant_category",
    "location",
    "device_type",
    "transaction_hour",
    "transactions_today",
    "average_amount",
    "account_age",
    "previous_fraud",
    "is_fraud"
]



df = pd.DataFrame(
    data,
    columns=columns
)



df.to_csv(
    "Dataset/fraud_transactions.csv",
    index=False
)


print("Dataset Generated Successfully")
print(df.head())
print(df["is_fraud"].value_counts())