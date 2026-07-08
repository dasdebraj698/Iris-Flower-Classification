# 🌸 Iris Flower Classification

A beginner-friendly machine learning project that classifies Iris flowers into three species — **Setosa**, **Versicolor**, and **Virginica** — based on their sepal and petal measurements.

## 📌 Overview

This project demonstrates the full ML workflow using the classic [Iris Species dataset](https://www.kaggle.com/datasets/uciml/iris) from Kaggle:

1. Load and explore the data
2. Visualize feature relationships and class separability
3. Preprocess (encode labels, scale features, train/test split)
4. Train and compare 5 classification algorithms
5. Evaluate the best model with accuracy, precision/recall, and a confusion matrix
6. Save the trained model for reuse
7. Run a prediction on a brand-new sample

## 📂 Project Structure

```
iris-classification/
├── data/
│   └── Iris.csv                # Dataset (150 samples, 4 features, 3 classes)
├── outputs/                    # Generated after running the script
│   ├── pairplot.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── best_model.joblib
│   ├── label_encoder.joblib
│   ├── scaler.joblib
│   └── feature_names.joblib
├── iris_classification.py      # Main training & evaluation script
├── download_dataset.py         # Optional: re-download dataset from Kaggle API
├── requirements.txt
└── README.md
```

## 📊 Dataset

- **Source:** [Kaggle – uciml/iris](https://www.kaggle.com/datasets/uciml/iris)
- **Samples:** 150 (50 per species)
- **Features:** `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`
- **Target:** `Species` (Iris-setosa, Iris-versicolor, Iris-virginica)

`data/Iris.csv` is already included, so the project runs out of the box. If you'd like to re-download it yourself from Kaggle directly, see [Getting the dataset from Kaggle](#-getting-the-dataset-from-kaggle-optional) below.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/iris-classification.git
cd iris-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python iris_classification.py
```

This will print EDA summaries and model comparison results to the console, and save all plots/model artifacts to the `outputs/` folder.

## 📥 Getting the dataset from Kaggle (optional)

If you want to fetch the dataset directly from Kaggle instead of using the one already in `data/`:

1. Create a free Kaggle account.
2. Go to **Account Settings → Create New API Token** — this downloads `kaggle.json`.
3. Place it at `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<you>\.kaggle\kaggle.json` (Windows).
4. Run:
   ```bash
   pip install kaggle
   python download_dataset.py
   ```

## 🤖 Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Simple linear baseline |
| K-Nearest Neighbors | Distance-based classifier |
| Decision Tree | Interpretable, rule-based |
| Random Forest | Ensemble of decision trees |
| SVM (RBF kernel) | Margin-based, handles non-linear boundaries |

Each model is evaluated with 5-fold cross-validation on the training set, then scored on a held-out 20% test set. The best-performing model is automatically selected, evaluated in detail, and saved to `outputs/best_model.joblib`.

## 📈 Example Results

On a typical run (test set of 30 samples):

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | ~0.96 | ~0.93 |
| K-Nearest Neighbors | ~0.97 | ~0.93 |
| Decision Tree | ~0.94 | ~0.93 |
| Random Forest | ~0.95 | ~0.90 |
| **SVM (RBF kernel)** | **~0.97** | **~0.97** |

*(Exact numbers can vary slightly by run/random seed.)*

Generated visuals include:
- **Pairplot** — feature relationships colored by species
- **Correlation heatmap** — how features relate to one another
- **Confusion matrix** — where the best model gets predictions right/wrong

## 🧠 Key ML Concepts Demonstrated

- Supervised multi-class classification
- Train/test split and cross-validation
- Feature scaling (StandardScaler)
- Label encoding for categorical targets
- Comparing multiple algorithms fairly
- Evaluation metrics: accuracy, precision, recall, F1-score, confusion matrix
- Model persistence with `joblib` for reuse without retraining

## 🔮 Using the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("outputs/best_model.joblib")
scaler = joblib.load("outputs/scaler.joblib")
encoder = joblib.load("outputs/label_encoder.joblib")
feature_names = joblib.load("outputs/feature_names.joblib")

sample = pd.DataFrame([[5.9, 3.0, 5.1, 1.8]], columns=feature_names)
sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)
print(encoder.inverse_transform(prediction)[0])  # -> Iris-virginica
```

## 🛠️ Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn
- matplotlib, seaborn
- joblib

## 📄 License

This project is released under the MIT License. The Iris dataset itself is a public domain classic dataset originally collected by Edgar Anderson and popularized by Ronald Fisher.
