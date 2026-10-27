"""Run the weather classification comparison."""

from pathlib import Path

import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from data_utils import FEATURES, clean_weather_data, engineer_features
from data_utils import fetch_weather_data, save_eda_plots
from model_utils import evaluate_predictions, predict_ann, save_confusion_matrix
from model_utils import save_learning_curves, split_and_scale_data
from model_utils import train_ann, train_logistic_regression


DATA_DIR = Path("data")
PLOTS_DIR = Path("plots")


def save_split_data(X_train, X_test, y_train, y_test) -> None:
    """Save the scaled training and test datasets."""
    train_df = pd.DataFrame(X_train, columns=FEATURES)
    train_df["target"] = y_train.to_numpy()
    test_df = pd.DataFrame(X_test, columns=FEATURES)
    test_df["target"] = y_test.to_numpy()
    train_df.to_csv(DATA_DIR / "weather_train.csv", index=False)
    test_df.to_csv(DATA_DIR / "weather_test.csv", index=False)


def main() -> None:
    """Collect data, train both models, and compare their results."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = fetch_weather_data()
    raw_df.to_csv(DATA_DIR / "weather_raw.csv", index=False)
    print("Data collected:", raw_df.shape)

    cleaned_df = clean_weather_data(raw_df)
    cleaned_df.to_csv(DATA_DIR / "weather_data_cleaned.csv", index=False)
    print("Data shape after cleaning:", cleaned_df.shape)

    model_df, X, y = engineer_features(cleaned_df)
    model_df.to_csv(DATA_DIR / "weather_model_dataset.csv", index=False)
    print("\nTarget distribution:")
    print(model_df["target"].value_counts())

    save_eda_plots(model_df, FEATURES, PLOTS_DIR)
    print(model_df.describe())

    X_train, X_test, y_train, y_test = split_and_scale_data(X, y)
    save_split_data(X_train, X_test, y_train, y_test)

    weights = compute_class_weight(
        "balanced", classes=sorted(y_train.unique()), y=y_train
    )
    class_weights_dict = dict(enumerate(weights))
    print("\nCalculated Class Weights for ANN:", class_weights_dict)

    model_ml = train_logistic_regression(X_train, y_train)
    y_pred_ml = model_ml.predict(X_test)
    ml_accuracy = evaluate_predictions(y_test, y_pred_ml, "ML")
    save_confusion_matrix(
        y_test,
        y_pred_ml,
        "Confusion Matrix - ML",
        "ml_confusion_matrix.png",
        PLOTS_DIR,
        "Blues",
    )

    model_ann, history = train_ann(
        X_train, y_train, X_test, y_test, class_weights_dict
    )
    _, ann_accuracy = model_ann.evaluate(X_test, y_test, verbose=0)
    y_pred_ann = predict_ann(model_ann, X_test)
    print("\n=== ANN RESULTS ===")
    print("Accuracy:", ann_accuracy)
    save_confusion_matrix(
        y_test,
        y_pred_ann,
        "Confusion Matrix - ANN",
        "ann_confusion_matrix.png",
        PLOTS_DIR,
        "Greens",
    )
    save_learning_curves(history, PLOTS_DIR)

    print("\n=== FINAL COMPARISON ===")
    print("ML Accuracy :", ml_accuracy)
    print("ANN Accuracy:", ann_accuracy)
    print("ANN performs better" if ann_accuracy > ml_accuracy else "ML performs better")


if __name__ == "__main__":
    main()
