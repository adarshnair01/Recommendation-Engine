import os
import json
import tensorflow as tf
import pickle
import logging
from backend.models.two_tower import build_two_tower_functional
from backend.preprocessing import MovieLensProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_model():
    logger.info("Starting final model training...")
    
    # 1. Load Data
    processor = MovieLensProcessor()
    processor.download_dataset()
    bundle = processor.preprocess()
    train_ds, test_ds = processor.get_datasets(bundle)
    
    user_vocab = bundle["user_vocab"]
    movie_vocab = bundle["movie_vocab"]
    genre_dim = bundle["genre_features"].shape[1]

    # 2. Load Best Hyperparameters
    params_path = "artifacts/best_params.json"
    if os.path.exists(params_path):
        with open(params_path, "r") as f:
            hp = json.load(f)
        logger.info(f"Loaded hyperparameters from {params_path}")
    else:
        hp = {
            "embedding_dim": 64,
            "learning_rate": 1e-3,
            "dense_units_1": 128,
            "dense_units_2": 64,
            "dropout_rate": 0.2
        }
        logger.info("Using default hyperparameters.")

    # 3. Build Model
    model, _, _ = build_two_tower_functional(
        user_vocab=user_vocab,
        movie_vocab=movie_vocab,
        genre_dim=genre_dim,
        embedding_dim=hp["embedding_dim"],
        dense_units=[hp["dense_units_1"], hp["dense_units_2"]],
        dropout_rate=hp["dropout_rate"]
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=hp["learning_rate"]),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.AUC(name="auc")]
    )

    # 4. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(filepath='artifacts/best_model.weights.h5', monitor='val_auc', mode='max', save_best_only=True, save_weights_only=True)
    ]

    # 5. Train
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=10,
        callbacks=callbacks
    )

    # 6. Save Metrics and Model
    # Note: For custom models, it's safer to save weights or use a specific format
    # We will save weights as requested for production-ready loading
    model.save_weights("artifacts/best_model.weights.h5")
    
    metrics = {
        "final_auc": float(max(history.history['val_auc'])),
        "final_loss": float(min(history.history['val_loss'])),
        "epochs_trained": len(history.history['loss'])
    }
    
    with open("artifacts/training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    
    logger.info(f"Training complete. Metrics saved: {metrics}")
    return metrics

if __name__ == "__main__":
    train_model()
