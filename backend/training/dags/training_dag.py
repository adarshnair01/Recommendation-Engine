from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
import os

# Add project root to path for imports
PROJECT_ROOT = "/Users/ayn8500/Recommendation Engine"
sys.path.append(PROJECT_ROOT)

def download_task(**kwargs):
    from backend.preprocessing import MovieLensProcessor
    processor = MovieLensProcessor()
    processor.download_dataset()

def preprocess_task(**kwargs):
    from backend.preprocessing import MovieLensProcessor
    processor = MovieLensProcessor()
    processor.preprocess()

def tuning_task(**kwargs):
    from backend.tuning import run_tuning
    run_tuning()

def train_task(**kwargs):
    from backend.train import train_model
    train_model()

default_args = {
    'owner': 'recsys_admin',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=10),
}

with DAG(
    'recsys_tf_training_pipeline',
    default_args=default_args,
    description='Automated retraining pipeline for Two-Tower model',
    schedule_interval='@daily',
    catchup=False,
    tags=['tensorflow', 'recsys'],
) as dag:

    dl_data = PythonOperator(
        task_id='download_dataset_task',
        python_callable=download_task,
    )

    prep_data = PythonOperator(
        task_id='preprocess_task',
        python_callable=preprocess_task,
    )

    tune_model = PythonOperator(
        task_id='hyperparameter_tuning_task',
        python_callable=tuning_task,
    )

    train_final_model = PythonOperator(
        task_id='train_final_model_task',
        python_callable=train_task,
    )

    dl_data >> prep_data >> tune_model >> train_final_model
