"""
Download the Iris dataset from Kaggle using the official Kaggle API.

Setup (one-time):
1. Create a Kaggle account: https://www.kaggle.com
2. Go to Account settings -> "Create New API Token" to download kaggle.json
3. Place kaggle.json at:
     Linux/Mac: ~/.kaggle/kaggle.json
     Windows:   C:\\Users\\<you>\\.kaggle\\kaggle.json
4. Run:  pip install kaggle
5. Run this script:  python download_dataset.py

This will download and unzip the dataset (uciml/iris) into the data/ folder
as Iris.csv, ready for use by iris_classification.py.

Note: data/Iris.csv is already included in this repo, so running this script
is only necessary if you want to re-download it yourself.
"""

import os
import zipfile

DATASET = "uciml/iris"
DATA_DIR = "data"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise SystemExit(
            "The 'kaggle' package is not installed. Run: pip install kaggle"
        )

    api = KaggleApi()
    api.authenticate()  # requires ~/.kaggle/kaggle.json

    print(f"Downloading dataset '{DATASET}' from Kaggle...")
    api.dataset_download_files(DATASET, path=DATA_DIR, unzip=True)
    print(f"Done. Files saved in '{DATA_DIR}/'")


if __name__ == "__main__":
    main()
