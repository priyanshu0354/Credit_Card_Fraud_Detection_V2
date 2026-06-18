# preprocess.py


import pandas as pd
import os
import joblib


from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.compose import ColumnTransformer



# Load Dataset

DATA_PATH = "Dataset/fraud_transactions.csv"


df = pd.read_csv(DATA_PATH)


print("Dataset Loaded")
print(df.head())



# Separate Features and Target

X = df.drop(
    "is_fraud",
    axis=1
)


y = df["is_fraud"]



# Categorical Features

categorical_features = [
    "transaction_type",
    "merchant_category",
    "location",
    "device_type"
]



# Numerical Features

numerical_features = [
    "amount",
    "transaction_hour",
    "transactions_today",
    "average_amount",
    "account_age",
    "previous_fraud"
]



# Preprocessing Pipeline

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            numerical_features
        ),


        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )

    ]

)



# Transform Data

X_processed = preprocessor.fit_transform(X)



print(
    "Processed Shape:",
    X_processed.shape
)



# Save preprocessing object

os.makedirs(
    "Models",
    exist_ok=True
)


joblib.dump(
    preprocessor,
    "Models/preprocessor.pkl"
)



# Save processed data

processed_df = pd.DataFrame(
    X_processed.toarray()
    if hasattr(X_processed, "toarray")
    else X_processed
)


processed_df["is_fraud"] = y.values



processed_df.to_csv(
    "Dataset/processed_fraud_data.csv",
    index=False
)



print(
    "Preprocessing Completed Successfully"
)