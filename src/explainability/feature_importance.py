# feature_importance.py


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


from config import (
    PROCESSED_DATA_PATH,
    MODEL_PATH
)



# Load dataset

data = pd.read_csv(
    PROCESSED_DATA_PATH
)



# Split features

X = data.drop(
    "is_fraud",
    axis=1
)



# Load model

model = joblib.load(
    MODEL_PATH
)



# Feature importance

importance = model.feature_importances_



feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": importance

})



# Sort values

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)



print("\nTop Fraud Detection Features:\n")

print(
    feature_importance.head(10)
)



# Save result

feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)



# Plot

plt.figure(
    figsize=(10,6)
)


plt.barh(
    feature_importance["Feature"].head(10),
    feature_importance["Importance"].head(10)
)


plt.xlabel(
    "Importance Score"
)


plt.ylabel(
    "Features"
)


plt.title(
    "Top Factors Affecting Fraud Prediction"
)


plt.gca().invert_yaxis()



plt.savefig(
    "feature_importance.png"
)


plt.show()