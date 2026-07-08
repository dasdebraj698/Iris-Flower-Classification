"""
Iris Flower Classification
===========================
Trains and evaluates machine learning models to classify Iris flowers
(setosa, versicolor, virginica) based on sepal/petal measurements.

Dataset: Iris Species (Kaggle: uciml/iris) — see data/Iris.csv
Author: Debraj
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
DATA_PATH = os.path.join("data", "Iris.csv")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the Iris dataset from CSV."""
    df = pd.read_csv(path)
    # Drop the Id column if present (not a predictive feature)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic exploratory info and save a pairplot + correlation heatmap."""
    print("\n=== Dataset shape ===")
    print(df.shape)

    print("\n=== First 5 rows ===")
    print(df.head())

    print("\n=== Summary statistics ===")
    print(df.describe())

    print("\n=== Class distribution ===")
    print(df["Species"].value_counts())

    print("\n=== Missing values ===")
    print(df.isnull().sum())

    # Pairplot of features colored by species
    sns.set_theme(style="ticks")
    pairplot = sns.pairplot(df, hue="Species", diag_kind="hist")
    pairplot.savefig(os.path.join(OUTPUT_DIR, "pairplot.png"))
    plt.close("all")

    # Correlation heatmap (numeric features only)
    plt.figure(figsize=(6, 5))
    numeric_df = df.drop(columns=["Species"])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close("all")

    print(f"\nSaved EDA plots to '{OUTPUT_DIR}/'")


def prepare_data(df: pd.DataFrame):
    """Split features/target, encode labels, and train/test split."""
    X = df.drop(columns=["Species"])
    y = df["Species"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, encoder, scaler, X.columns.tolist()


def get_models():
    """Return a dictionary of candidate models to compare."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM (RBF kernel)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test, encoder):
    """Train each candidate model, evaluate on test data, and return the best one."""
    models = get_models()
    results = {}

    print("\n=== Model comparison (5-fold cross-validation on training data) ===")
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        results[name] = {
            "model": model,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "test_accuracy": test_acc,
            "y_pred": y_pred,
        }

        print(
            f"{name:22s} | CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
            f" | Test accuracy: {test_acc:.4f}"
        )

    best_name = max(results, key=lambda n: results[n]["test_accuracy"])
    best = results[best_name]

    print(f"\n=== Best model: {best_name} (test accuracy: {best['test_accuracy']:.4f}) ===")
    print("\nClassification report:")
    print(
        classification_report(
            y_test, best["y_pred"], target_names=encoder.classes_
        )
    )

    cm = confusion_matrix(y_test, best["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plt.close("all")

    return best_name, best, results


def save_artifacts(best_name, best, encoder, scaler, feature_names):
    """Persist the trained model, label encoder, and scaler for reuse."""
    joblib.dump(best["model"], os.path.join(OUTPUT_DIR, "best_model.joblib"))
    joblib.dump(encoder, os.path.join(OUTPUT_DIR, "label_encoder.joblib"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
    joblib.dump(feature_names, os.path.join(OUTPUT_DIR, "feature_names.joblib"))
    print(f"\nSaved best model ('{best_name}') and preprocessing objects to '{OUTPUT_DIR}/'")


def predict_sample(model, scaler, encoder, feature_names, measurements: list):
    """Predict the species for a single new flower measurement."""
    sample_df = pd.DataFrame([measurements], columns=feature_names)
    sample_scaled = scaler.transform(sample_df)
    pred = model.predict(sample_scaled)
    return encoder.inverse_transform(pred)[0]


def main():
    print("Loading data...")
    df = load_data()

    explore_data(df)

    print("\nPreparing train/test split...")
    X_train, X_test, y_train, y_test, encoder, scaler, feature_names = prepare_data(df)

    best_name, best, all_results = train_and_evaluate(X_train, X_test, y_train, y_test, encoder)

    save_artifacts(best_name, best, encoder, scaler, feature_names)

    # Example prediction on a new, unseen sample
    example = [5.9, 3.0, 5.1, 1.8]  # sepal_length, sepal_width, petal_length, petal_width
    prediction = predict_sample(best["model"], scaler, encoder, feature_names, example)
    print(f"\nExample prediction for measurements {example} -> {prediction}")


if __name__ == "__main__":
    main()
