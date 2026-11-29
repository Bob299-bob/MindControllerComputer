
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import os
import joblib

from eeg_processor import load_eeg_data


app = FastAPI(
    title="Mind Controlled Computer API",
    description="EEG-based Brain Computer Interface educational prototype",
    version="1.0"
)


# Angular frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "https://mindcontrollercomputer245.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

MODEL_PATH = "models/bci_model.pkl"

cached_epochs = None


def get_epochs():

    global cached_epochs

    if cached_epochs is None:
        cached_epochs = load_eeg_data()

    return cached_epochs


def get_model():

    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=400,
            detail="AI model not trained. Run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


@app.get("/")
def home():

    return {
        "message": "Mind Controlled Computer API is running!"
    }


@app.get("/api/status")
def status():

    return {
        "status": "Running",
        "project": "Mind Controlled Computer",
        "model_trained": os.path.exists(MODEL_PATH),
        "hardware_connected": False,
        "data_source": "PhysioNet Public EEG Dataset"
    }


@app.get("/api/signals/sample")
def sample_signals(sample_index: int = 0):

    try:

        epochs = get_epochs()

        if sample_index < 0 or sample_index >= len(epochs):
            raise ValueError("Invalid sample index.")

        signal = epochs.get_data()[sample_index]

        return {
            "sample_index": sample_index,
            "channels": epochs.ch_names,
            "times": epochs.times.tolist(),
            "signals": signal.tolist()
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.get("/api/predict-demo")
def predict_demo(sample_index: int = 0):

    try:

        model = get_model()

        epochs = get_epochs()

        if sample_index < 0 or sample_index >= len(epochs):
            raise ValueError("Invalid sample index.")

        X = epochs.get_data()[sample_index:sample_index + 1]

        prediction = int(model.predict(X)[0])

        labels = {
            value: key
            for key, value in epochs.event_id.items()
        }

        predicted_label = labels[prediction]

        actual_label = labels[
            int(epochs.events[sample_index, -1])
        ]

        return {
            "sample_index": sample_index,
            "prediction": predicted_label,
            "actual_label": actual_label,
            "is_correct": predicted_label == actual_label
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
