# 🚀 Professional Two-Tower Recommendation Engine

A production-grade, scalable recommendation system built with **TensorFlow 2.x**, **FastAPI**, **Apache Airflow**, and **Streamlit**. Designed for high-concurrency (10M+ users) and sub-50ms inference latency.

## 🏗️ Architecture

The system utilizes a **Hybrid Two-Tower Neural Network** architecture:

1.  **User Tower**: Processes user context (IDs) through embedding and deep dense layers with ReLU activation and L2 normalization.
2.  **Item Tower**: Processes item context (IDs + Genre Multi-hot features) to project items into the same latent space as users.
3.  **Similarity Engine**: Computes Dot Product similarity between normalized embeddings to rank candidates.

### Retraining Pipeline (Airflow)
The pipeline automates:
- **Data Ingestion**: Pulls latest MovieLens interaction data.
- **Preprocessing**: Feature engineering and multi-hot genre encoding.
- **HP Tuning**: Keras Tuner (Bayesian Optimization) to find optimal embedding dimensions and learning rates.
- **Final Training**: Trains the model with EarlyStopping and ModelCheckpointing.
- **Artifact Management**: Saves model weights and metadata for the inference server.

## ❄️ Cold-Start Strategy
For new users without historical data, the system implements a **Popularity-based Heuristic** fallback. The inference server detects unknown User IDs and returns top-trending items based on global interaction counts.

## ⚡ Latency & Scalability
- **Sub-50ms Latency**: Achieved by precomputing all item embeddings at startup and using efficient `numpy` matrix multiplication for ranking.
- **Scalability**: For 10M+ users, the ranking layer can be replaced with an Approximate Nearest Neighbor (ANN) search engine like **ScaNN**, **FAISS**, or **Vertex AI Matching Engine**.

## 🚀 Getting Started

### Prerequisites
- Docker & Docker Compose
- (Optional) Conda with Python 3.10

### Run with Docker (Recommended)
```bash
docker-compose up --build
```

- **Airflow UI**: `http://localhost:8080` (Manage retraining)
- **FastAPI Inference**: `http://localhost:8000/docs` (Real-time recs)
- **Streamlit Dashboard**: `http://localhost:8501` (Insights & Testing)

### Local Development (Conda)
```bash
conda activate rec-engine
export PYTHONPATH=$PYTHONPATH:$(pwd)
export TF_USE_LEGACY_KERAS=1

# 1. Run tuning
python backend/tuning.py

# 2. Run training
python backend/train.py

# 3. Start Inference
python backend/inference/main.py

# 4. Launch Dashboard
streamlit run frontend/dashboard.py
```

## 📊 Dashboard Features
- **Validation Metrics**: Real-time AUC and Loss monitoring.
- **Hyperparameter Trace**: View optimal configurations from the latest tuning run.
- **User Simulator**: Test recommendations for specific User IDs.
- **Cold Start Simulation**: Verify fallback logic for new users.

## 🛠️ Future Improvements
- **ANN Integration**: Integration with ScaNN for O(log N) retrieval.
- **Feature Store**: Decoupling feature engineering with Redis or Feast.
- **A/B Testing**: Integrated framework for comparing model versions.
- **Streaming Ingestion**: Kafka for real-time interaction processing.
