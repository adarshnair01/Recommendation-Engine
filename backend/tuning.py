import os
import json
import optuna
import tensorflow as tf
import numpy as np
import logging
import pickle
from backend.models.two_tower import build_two_tower_functional
from backend.preprocessing import MovieLensProcessor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def objective(trial, train_ds, test_ds, user_vocab, movie_vocab, genre_dim):
    # Define hyperparameter search space
    embedding_dim = trial.suggest_int("embedding_dim", 32, 128, step=32)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    dense_units_1 = trial.suggest_int("dense_units_1", 64, 256, step=64)
    dense_units_2 = trial.suggest_int("dense_units_2", 32, 128, step=32)
    dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.5)

    # Build model with trial hyperparameters
    model, _, _ = build_two_tower_functional(
        user_vocab=user_vocab,
        movie_vocab=movie_vocab,
        genre_dim=genre_dim,
        embedding_dim=embedding_dim,
        dense_units=[dense_units_1, dense_units_2],
        dropout_rate=dropout_rate
    )

    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.AUC(name="auc")]
    )

    # Train for a few epochs
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=3,
        verbose=0
    )

    # Return the best validation AUC
    return max(history.history["val_auc"])

def run_tuning():
    logger.info("Starting hyperparameter tuning with Optuna...")
    
    # 1. Prepare data
    processor = MovieLensProcessor()
    processor.download_dataset()
    bundle = processor.preprocess()
    train_ds, test_ds = processor.get_datasets(bundle)

    user_vocab = bundle["user_vocab"]
    movie_vocab = bundle["movie_vocab"]
    genre_dim = bundle["genre_features"].shape[1]

    # 2. Run Optimization
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, train_ds, test_ds, user_vocab, movie_vocab, genre_dim),
        n_trials=10
    )

    # 3. Save Results
    best_params = study.best_params
    logger.info(f"Best Hyperparameters: {best_params}")
    
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
    
    # Save study results for dashboard visualization
    with open("artifacts/optuna_study.pkl", "wb") as f:
        pickle.dump(study, f)

    logger.info("Tuning complete. Best parameters saved to artifacts/best_params.json")
    return best_params

if __name__ == "__main__":
    run_tuning()
