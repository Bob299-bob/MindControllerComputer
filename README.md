# Mind Controller Computer – Backend

A Brain-Computer Interface (BCI) learning project that explores how EEG motor-imagery signals can be processed and used to support simple computer-control interactions.

## Project Overview

This repository contains the Python backend and EEG-processing side of the Mind Controller Computer project. It uses EEG data and signal-processing / machine-learning techniques to demonstrate a basic BCI workflow.

The current demo is software-based and does not require the user to connect physical EEG hardware.

## Highlights

- EEG data processing using MNE-Python
- Motor-imagery experiment data workflow
- Working with EEG channels such as C3, Cz, and C4
- Band-pass filtering and feature preparation
- Left/right motor-imagery classification workflow
- API layer for communication with the frontend

## Technology Stack

- Python
- FastAPI
- MNE-Python
- NumPy
- Scientific Python / machine-learning libraries

## Prerequisites

- Python 3.10 or a compatible version
- pip
- Git

## Run Locally

```bash
git clone https://github.com/Bob299-bob/MindControllerComputer.git
cd MindControllerComputer
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API using the FastAPI application module present in this repository. For example, if the application object is `app` inside `main.py`:

```bash
uvicorn main:app --reload
```

If your entry-point filename differs, replace `main:app` with the correct `<module>:<application>` value.

## Frontend

The companion interface is available in [MindControllerComputer-UI](https://github.com/Bob299-bob/MindControllerComputer-UI).

## Deployment

Backend demo: https://mind-controlled-computer-api.onrender.com

## Important

This is an educational BCI prototype, not a medical device or a clinical brain-monitoring system. Model predictions are experimental and should not be used for medical decisions.

## Author

Boby Gupta
