import os


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# Dataset

DATASET_PATH = os.path.join(
    BASE_DIR,
    "Dataset",
    "fraud_transactions.csv"
)


PROCESSED_DATA_PATH = os.path.join(
    BASE_DIR,
    "Dataset",
    "processed_fraud_data.csv"
)



# Models

MODEL_DIR = os.path.join(
    BASE_DIR,
    "Models"
)


MODEL_PATH = os.path.join(
    MODEL_DIR,
    "fraud_model.pkl"
)


PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR,
    "preprocessor.pkl"
)


RESULT_PATH = os.path.join(
    MODEL_DIR,
    "model_results.csv"
)