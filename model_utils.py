"""Utilities for splitting data and training the two classification models."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense


def split_and_scale_data(X, y):
    """Split raw data first, then fit a scaler only on the training data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_logistic_regression(X_train, y_train):
    """Train the Logistic Regression baseline model."""
    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(X_train, y_train)
    return model


def train_ann(X_train, y_train, X_test, y_test, class_weights_dict):
    """Train the Keras Sequential artificial neural network."""
    model = Sequential()
    model.add(Dense(16, activation="relu", input_shape=(X_train.shape[1],)))
    model.add(Dense(8, activation="relu"))
    model.add(Dense(3, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=60,
        batch_size=32,
        validation_data=(X_test, y_test),
        class_weight=class_weights_dict,
        verbose=1,
    )
    return model, history


def save_confusion_matrix(y_test, predictions, title, filename, plots_dir, cmap):
    """Save a model confusion matrix plot."""
    confusion_matrix = metrics.confusion_matrix(y_test, predictions)
    sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap=cmap)
    plt.title(title)
    plt.savefig(Path(plots_dir) / filename, bbox_inches="tight")
    plt.close()


def save_learning_curves(history, plots_dir: Path) -> None:
    """Save the ANN loss and accuracy learning curves."""
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("ANN Loss Curve")
    plt.savefig(plots_dir / "ann_loss_curve.png", bbox_inches="tight")
    plt.close()

    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.legend()
    plt.title("ANN Accuracy Curve")
    plt.savefig(plots_dir / "ann_accuracy_curve.png", bbox_inches="tight")
    plt.close()


def evaluate_predictions(y_test, predictions, model_name):
    """Print and return accuracy and a classification report."""
    accuracy = metrics.accuracy_score(y_test, predictions)
    print(f"\n=== {model_name} RESULTS ===")
    print("Accuracy:", accuracy)
    print(metrics.classification_report(y_test, predictions))
    return accuracy


def predict_ann(model, X_test):
    """Convert ANN probabilities into predicted class labels."""
    return np.argmax(model.predict(X_test), axis=1)
