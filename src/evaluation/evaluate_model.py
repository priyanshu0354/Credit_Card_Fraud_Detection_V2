# evaluate_model.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt

import sys
import os


sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../.."
        )
    )
)



from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    classification_report
)

from sklearn.model_selection import train_test_split


from config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH
)



# Load processed dataset

data = pd.read_csv(
    PROCESSED_DATA_PATH
)


# Split features and target

X = data.drop(
    "is_fraud",
    axis=1
)


y = data["is_fraud"]



# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# Load model

model = joblib.load(
    MODEL_PATH
)



# Prediction

y_pred = model.predict(
    X_test
)


y_probability = model.predict_proba(
    X_test
)[:,1]



# Classification Report

print(
    classification_report(
        y_test,
        y_pred
    )
)



# =========================
# Confusion Matrix
# =========================


cm = confusion_matrix(
    y_test,
    y_pred
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm
)


display.plot()

plt.title(
    "Fraud Detection Confusion Matrix"
)


plt.savefig(
    "confusion_matrix.png"
)


plt.show()



# =========================
# ROC Curve
# =========================


fpr, tpr, threshold = roc_curve(
    y_test,
    y_probability
)


auc_score = roc_auc_score(
    y_test,
    y_probability
)


plt.figure()


plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc_score:.3f}"
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC Curve - Fraud Detection"
)


plt.legend()


plt.savefig(
    "roc_curve.png"
)


plt.show()



print(
    "ROC-AUC Score:",
    auc_score
)