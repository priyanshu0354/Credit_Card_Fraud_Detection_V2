# predict.py

import joblib
import pandas as pd



# Load model and preprocessor

model = joblib.load(
    "Models/fraud_model.pkl"
)


preprocessor = joblib.load(
    "Models/preprocessor.pkl"
)



def predict_transaction(user_input):


    # Convert input into dataframe

    input_df = pd.DataFrame(
        [user_input]
    )



    # Apply preprocessing

    processed_input = preprocessor.transform(
        input_df
    )



    # Prediction

    prediction = model.predict(
        processed_input
    )


    probability = model.predict_proba(
        processed_input
    )[0][1]



    if prediction[0] == 1:

        result = "Fraudulent Transaction"

    else:

        result = "Normal Transaction"



    return result, probability





# Testing

if __name__ == "__main__":


    sample_transaction = {


        "amount":50000,

        "transaction_type":"Online",

        "merchant_category":"Electronics",

        "location":"International",

        "device_type":"Mobile",

        "transaction_hour":2,

        "transactions_today":15,

        "average_amount":5000,

        "account_age":12,

        "previous_fraud":1

    }



    result, probability = predict_transaction(
        sample_transaction
    )



    print(
        "Prediction:",
        result
    )


    print(
        "Fraud Probability:",
        round(probability*100,2),
        "%"
    )