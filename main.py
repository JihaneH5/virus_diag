"""Full pipeline: data -> preprocessing -> training -> evaluation -> saved models -> diagnosis.

Models and optimizers are built by the Factory from config.py."""
import os

import config
from app.clinical_predictor import ClinicalPredictor
from core.dataset import Dataset
from core.factory import create_model
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer
from utils.preprocessing import Preprocessor, train_test_split


def main():
    # 1. Data (the CSV is created with fictitious patients if it does not exist)
    dataset = Dataset(config.DATA_PATH)
    X, y = dataset.load()
    print(f"Dataset: {len(dataset)} patients, {X.shape[1]} features, "
          f"{y.mean():.0%} infected")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, seed=config.SEED)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 2. Interchangeable models, created by the Factory from the configuration
    models = {name: create_model(name, **params)
              for name, params in config.MODEL_CONFIGS.items()}

    # 3. Train -> evaluate -> save each one
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        trainer = Trainer(model, Preprocessor())
        trainer.train(X_train, y_train, verbose=True)

        results = Evaluator(model, trainer.preprocessor).evaluate(X_test, y_test)
        Evaluator.report(name, results)

        path = trainer.save(config.MODELS_DIR, name)
        print(f"  saved -> {path}")

    # 4. Diagnose with a saved model, without any training code
    print("\n--- Diagnosis with ClinicalPredictor ---")
    model, preprocessor = Trainer.load(
        os.path.join(config.MODELS_DIR, f"{config.DEPLOYED_MODEL}.pkl"))
    predictor = ClinicalPredictor(model, preprocessor)

    sick = {"age": 52, "temperature": 39.1, "cough": 1, "fatigue": 1, "loss_smell": 1,
            "contact": 1, "oxygen_saturation": 91, "heart_rate": 108, "wbc_count": 12.4,
            "crp": 62}
    healthy = {"age": 30, "temperature": 36.8, "cough": 0, "fatigue": 0, "loss_smell": 0,
               "contact": 0, "oxygen_saturation": 98, "heart_rate": 72, "wbc_count": 6.5,
               "crp": 2.1}
    for label, patient in [("Patient A", sick), ("Patient B", healthy)]:
        print(f"{label}: {predictor.diagnose(patient)} "
              f"(p = {predictor.probability(patient):.1%})")


if __name__ == "__main__":
    main()
