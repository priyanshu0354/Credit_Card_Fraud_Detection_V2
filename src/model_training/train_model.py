# train_model.py

import pandas as pd
import joblib
import os


from sklearn.model_selection import train_test_split


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


from xgboost import XGBClassifier


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)



# Load processed dataset

data = pd.read_csv(
    "Dataset/processed_fraud_data.csv"
)


print("Processed Dataset Loaded")



# Split Features and Target

X = data.drop(
    "is_fraud",
    axis=1
)


y = data["is_fraud"]



# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



print(
    "Training Data:",
    X_train.shape
)

print(
    "Testing Data:",
    X_test.shape
)



# Models

models = {


    "Logistic Regression":
    LogisticRegression(
        max_iter=1000
    ),



    "Random Forest":
    RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),



    "XGBoost":
    XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        random_state=42
    )

}



results = {}


best_model = None
best_f1 = 0



# Training Loop

for name, model in models.items():


    print("\nTraining:", name)



    model.fit(
        X_train,
        y_train
    )


    prediction = model.predict(
        X_test
    )


    probability = model.predict_proba(
        X_test
    )[:,1]



    accuracy = accuracy_score(
        y_test,
        prediction
    )


    precision = precision_score(
        y_test,
        prediction
    )


    recall = recall_score(
        y_test,
        prediction
    )


    f1 = f1_score(
        y_test,
        prediction
    )


    roc_auc = roc_auc_score(
        y_test,
        probability
    )



    results[name] = {

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc

    }



    print(
        classification_report(
            y_test,
            prediction
        )
    )


    print(
        "ROC-AUC:",
        roc_auc
    )



    # Select best model

    if f1 > best_f1:

        best_f1 = f1

        best_model = model





# Results

results_df = pd.DataFrame(
    results
).T


print("\nModel Comparison")
print(results_df)



# Save Model

os.makedirs(
    "Models",
    exist_ok=True
)


joblib.dump(
    best_model,
    "Models/fraud_model.pkl"
)



results_df.to_csv(
    "Models/model_results.csv"
)



print(
    "\nBest Model Saved Successfully"
)


print(
    "Best F1 Score:",
    best_f1
)