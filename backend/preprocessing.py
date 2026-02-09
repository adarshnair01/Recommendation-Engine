import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import logging
from typing import Tuple, Dict, Any, List
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MovieLensProcessor:
    def __init__(self, data_dir: str = "backend/data", artifacts_dir: str = "artifacts"):
        self.data_dir = data_dir
        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)
        self.ratings_path = os.path.join(data_dir, "ratings.csv")
        self.movies_path = os.path.join(data_dir, "movies.csv")
        self.mlb = MultiLabelBinarizer()

    def download_dataset(self):
        """Downloads the MovieLens dataset if not present."""
        if not os.path.exists(self.ratings_path) or not os.path.exists(self.movies_path):
            logger.info("Dataset not found. Downloading...")
            import requests
            import zipfile
            import io
            url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
            r = requests.get(url)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            os.makedirs(self.data_dir, exist_ok=True)
            z.extractall(self.data_dir)
            
            source_dir = os.path.join(self.data_dir, "ml-latest-small")
            for file in os.listdir(source_dir):
                os.rename(os.path.join(source_dir, file), os.path.join(self.data_dir, file))
            logger.info("Download complete.")
        else:
            logger.info("Dataset already exists.")

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        ratings = pd.read_csv(self.ratings_path)
        movies = pd.read_csv(self.movies_path)
        return ratings, movies

    def preprocess(self) -> Dict[str, Any]:
        ratings, movies = self.load_data()
        
        # Convert IDs to strings for StringLookup
        ratings['userId'] = ratings['userId'].astype(str)
        ratings['movieId'] = ratings['movieId'].astype(str)
        movies['movieId'] = movies['movieId'].astype(str)

        # Genre features
        movies['genres_list'] = movies['genres'].apply(lambda x: x.split('|'))
        genre_features = self.mlb.fit_transform(movies['genres_list']).astype(np.float32)
        
        # Popularity (for cold start) - based on rating counts
        popularity = ratings.groupby('movieId').size().sort_values(ascending=False).index.tolist()
        
        # Save vocabs and mapping
        user_vocab = ratings['userId'].unique().tolist()
        movie_vocab = movies['movieId'].unique().tolist()
        
        # Create a mapping of movieId to its index in the movies dataframe/genre_features
        movie_to_idx = {m_id: i for i, m_id in enumerate(movie_vocab)}
        
        # Target: Implicit feedback (1 if rated)
        # Note: MovieLens is explicit, but Two-Tower often treats it as implicit or 
        # we can train with ratings. Here we'll simplify to binary for Two-Tower retrieval.
        ratings['label'] = (ratings['rating'] >= 3.5).astype(np.float32)

        data_bundle = {
            "ratings": ratings,
            "movies": movies,
            "user_vocab": user_vocab,
            "movie_vocab": movie_vocab,
            "genre_features": genre_features,
            "movie_to_idx": movie_to_idx,
            "popularity_ranking": popularity[:100] # Top 100
        }
        
        with open(os.path.join(self.artifacts_dir, "preprocessed_metadata.pkl"), "wb") as f:
            pickle.dump({
                "user_vocab": user_vocab,
                "movie_vocab": movie_vocab,
                "genre_features": genre_features,
                "movie_to_idx": movie_to_idx,
                "popularity_ranking": data_bundle["popularity_ranking"]
            }, f)
            
        logger.info("Preprocessing complete and metadata saved.")
        return data_bundle

    def get_datasets(self, data_bundle: Dict[str, Any], batch_size: int = 512) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        ratings = data_bundle["ratings"]
        movie_to_idx = data_bundle["movie_to_idx"]
        genre_features = data_bundle["genre_features"]
        
        # Prepare genre features for mapping in Dataset
        # Instead of lookup in map (slow), we can join or pre-map
        movie_genres_map = {m_id: genre_features[movie_to_idx[m_id]] for m_id in data_bundle["movie_vocab"]}
        
        def map_fn(u, m, l):
            # This is a bit complex for tf.data.Dataset.from_tensor_slices if we want fast lookup
            # Let's just create the arrays first
            return {"user_id": u, "movie_id": m}, l

        train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)

        def make_ds(df):
            genres = np.array([movie_genres_map[m_id] for m_id in df["movieId"]])
            
            ds = tf.data.Dataset.from_tensor_slices(({
                "user_id_input": df["userId"].values,
                "item_id_input": df["movieId"].values,
                "genres_input": genres
            }, df["label"].values))
            
            return ds.shuffle(10000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        return make_ds(train_df), make_ds(test_df)

if __name__ == "__main__":
    processor = MovieLensProcessor()
    processor.download_dataset()
    bundle = processor.preprocess()
    train_ds, test_ds = processor.get_datasets(bundle)
    for x, y in train_ds.take(1):
        print(x["user_id"][:2], x["genres"][:2], y[:2])
