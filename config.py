"""Experiment configuration: which models to train and with which optimizer.

main.py reads this and builds everything through the Factory, so changing an
experiment never requires touching the training code."""

MODEL_CONFIGS = {
    "logistic_regression": {
        "optimizer": {"name": "sgd", "lr": 0.1},
        "epochs": 200,
    },
    "neural_network": {
        "hidden": 16,
        "optimizer": {"name": "adam", "lr": 0.01},
        "epochs": 150,
    },
}

DATA_PATH = "data/patient_data.csv"
MODELS_DIR = "models"
DEPLOYED_MODEL = "neural_network"
TEST_SIZE = 0.2
SEED = 42
