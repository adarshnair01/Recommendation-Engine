from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
import pickle
import os
import json
import logging
import pandas as pd
from typing import List, Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Two-Tower RecSys Inference API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/artifacts/metrics")
async def get_metrics():
    path = "artifacts/training_metrics.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Metrics not found")

@app.get("/artifacts/params")
async def get_params():
    path = "artifacts/best_params.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Params not found")

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[Dict[str, Any]]
    note: str = ""

# Global state
model = None
user_model = None
item_model = None
metadata = None
precomputed_item_embeddings = None
popular_ranking = None
movie_catalog = None

def load_resources():
    global model, user_model, item_model, metadata, precomputed_item_embeddings, popular_ranking, movie_catalog
    
    logger.info("Loading inference resources...")
    
    # Load metadata
    with open("artifacts/preprocessed_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    
    # Load Best Params
    with open("artifacts/best_params.json", "r") as f:
        hp = json.load(f)
    
    # Load Model structure
    from backend.models.two_tower import build_two_tower_functional
    model, user_model, item_model = build_two_tower_functional(
        user_vocab=metadata["user_vocab"],
        movie_vocab=metadata["movie_vocab"],
        genre_dim=metadata["genre_features"].shape[1],
        embedding_dim=hp["embedding_dim"],
        dense_units=[hp["dense_units_1"], hp["dense_units_2"]],
        dropout_rate=hp["dropout_rate"]
    )
    
    # Build model by calling it
    dummy_input = [
        np.array([metadata["user_vocab"][0]]),
        np.array([metadata["movie_vocab"][0]]),
        np.array([metadata["genre_features"][0]])
    ]
    model(dummy_input)
    
    # Load weights into the main model (sub-models share layers and will automatically sync)
    model.load_weights("artifacts/best_model.weights.h5")
    
    # Precompute Item Embeddings for all movies
    logger.info("Precomputing item embeddings...")
    movie_ids = np.array(metadata["movie_vocab"], dtype=object)
    genres = np.array(metadata["genre_features"])
    
    # Inference using the item sub-model
    precomputed_item_embeddings = item_model.predict({
        "item_id_input": movie_ids,
        "genres_input": genres
    }, verbose=0, batch_size=1024)
    
    # Load movie catalog for titles
    movie_catalog = pd.read_csv("backend/data/movies.csv")
    movie_catalog['movieId'] = movie_catalog['movieId'].astype(str)
    
    popular_ranking = metadata["popularity_ranking"]
    logger.info("Resources loaded successfully.")

@app.on_event("startup")
async def startup_event():
    load_resources()

@app.get("/recommend", response_model=RecommendationResponse)
async def recommend(user_id: int, top_k: int = 10):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    user_str = str(user_id)
    
    # Cold Start Check
    if user_str not in metadata["user_vocab"]:
        logger.info(f"Cold start for user {user_id}")
        recs = movie_catalog[movie_catalog['movieId'].isin(popular_ranking)].head(top_k)
        recs_dict = recs[['movieId', 'title', 'genres']].to_dict(orient='records')
        for rec in recs_dict:
            rec['score'] = 0.0
        return RecommendationResponse(
            user_id=user_id,
            recommendations=recs_dict,
            note="Cold start fallback (Popularity based)"
        )
    
    # Existing User Inference
    user_emb = user_model.predict({"user_id_input": np.array([user_str], dtype=object)}, verbose=0)
    
    # Fast Dot Product Similarity
    scores = np.dot(user_emb, precomputed_item_embeddings.T)[0]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    top_scores = scores[top_indices]
    
    # Map back to IDs and titles
    top_movie_ids = [metadata["movie_vocab"][i] for i in top_indices]
    recs = movie_catalog[movie_catalog['movieId'].isin(top_movie_ids)].copy()
    
    # Sort to match original ranking
    recs['movieId'] = pd.Categorical(recs['movieId'], categories=top_movie_ids, ordered=True)
    recs = recs.sort_values('movieId')

    # Add scores to records
    recs_dict = recs[['movieId', 'title', 'genres']].to_dict(orient='records')
    for i, rec in enumerate(recs_dict):
        rec['score'] = float(top_scores[i])

    return RecommendationResponse(
        user_id=user_id,
        recommendations=recs_dict
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
