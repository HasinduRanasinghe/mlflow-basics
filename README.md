# MLflow Simple Regression Example (Local Environment)

## Overview
This repository contains a simple example demonstrating how to use MLflow in a local Python environment to track a machine learning experiment with a linear regression model.

## Features
- Generates synthetic regression data using scikit-learn
- Trains a linear regression model
- Tracks experiment parameters, metrics, and model using MLflow
- Logs training data as an artifact
- Provides programmatic access to experiment results
- Supports MLflow UI for visualization at `http://localhost:5000`

## Prerequisites
- Python 3.12
- A local Python environment (`venv` or `conda`)

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/HasinduRanasinghe/mlflow-basics.git
   cd mlflow-basics
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```bash
   pip install mlflow==3.14 scikit-learn==1.7.1 pandas==2.3.1
   ```

## Usage
1. Run the `mlflow_basic_lr.py` script:
   ```bash
   python mlflow_basic_lr.py
   ```
   This will:
   - Generate synthetic regression data
   - Train a linear regression model
   - Log parameters, metrics, model, and a sample dataset to MLflow
   - Print the Mean Squared Error (MSE), MLflow Run ID, and a summary of experiment runs

2. Start the MLflow UI to visualize results:
   ```bash
   mlflow ui --port 5000
   ```
   - Open your browser and navigate to `http://localhost:5000` to view the MLflow UI.
   - Explore experiment details, including metrics, parameters, and artifacts.

3. Inspect artifacts:
   - Artifacts (`train_data.csv`, model) are stored in the `mlruns` directory under `mlruns/<experiment_id>/<run_id>/artifacts/`.
   - Use the MLflow UI or your file explorer to view them.

## File Structure
- `mlflow_basic_lr.py`: Main script for running the MLflow experiment locally
- `README.md`: This file
- `mlruns/`: Directory created by MLflow to store experiment data (generated after running the script)
- `.gitignore`: Git Ignore file
- `train_data.csv`: Synthetic Data

## Notes
- The `mlruns` directory stores all experiment data and is created in the same directory as `mlflow_basic_lr.py`.
- Ensure port 5000 is free for the MLflow UI, or specify a different port with `mlflow ui --port <port>`.
- If you run `mlflow ui` from a different directory than where `mlruns` is located, the UI won’t show any experiments.
- To query experiment results programmatically, the script includes code to display run details (MSE, model type).
