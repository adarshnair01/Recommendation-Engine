import pandas as pd
import requests
import zipfile
import io
import os

def download_movielens():
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    print(f"Downloading dataset from {url}...")
    r = requests.get(url)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    
    extract_path = "backend/data/raw"
    os.makedirs(extract_path, exist_ok=True)
    z.extractall(extract_path)
    print(f"Extracted to {extract_path}")

    # Move files to a more accessible location
    source_dir = os.path.join(extract_path, "ml-latest-small")
    for file in os.listdir(source_dir):
        os.rename(os.path.join(source_dir, file), os.path.join("backend/data", file))
    
    print("Data ready in backend/data")

if __name__ == "__main__":
    download_movielens()
