
import os
import joblib

from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from mne.decoding import CSP
from eeg_processor import load_eeg_data


MODEL_PATH = "models/bci_model.pkl"


def train_model():

    print("Loading EEG dataset...")

    epochs = load_eeg_data()

    # EEG signals
    X = epochs.get_data()

    # Actual labels
    y = epochs.events[:, -1]

    print("Total samples:", len(X))
    print("Label distribution:", {
        "Left": int((y == epochs.event_id["Left"]).sum()),
        "Right": int((y == epochs.event_id["Right"]).sum())
    })

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Machine Learning pipeline
    model = Pipeline([
        (
            "csp",
            CSP(
                n_components=2,
                reg="ledoit_wolf",
                log=True,
                norm_trace=False
            )
        ),
        (
            "lda",
            LinearDiscriminantAnalysis()
        )
    ])

    print("\nTraining AI model...")

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("\nModel training completed!")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[
                epochs.event_id["Left"],
                epochs.event_id["Right"]
            ],
            target_names=["Left", "Right"],
            zero_division=0
        )
    )

    # Save trained model
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("Model saved at:", MODEL_PATH)

    return accuracy


if __name__ == "__main__":
    train_model()
