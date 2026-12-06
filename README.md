# Inventory Anomaly Detection System

A machine-learning application for identifying unusual inventory behaviour, highlighting operational risk, and supporting better stock decisions.

## Project structure

```text
.
├── app.py                         # Flask application entry point
├── requirements.txt               # Python dependencies
├── src/                           # Application and ML source modules
│   ├── anomaly_detection.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── generate_data.py
├── data/                          # Input datasets
├── models/                        # Trained model artifacts
├── notebooks/                     # Exploratory analysis notebooks
├── visualizations/                # Saved charts and figures
├── reports/                       # Evaluation outputs and reports
├── tests/                         # Automated tests
└── docs/                          # Project documentation
```

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Train the anomaly-detection models from the repository root:

   ```bash
   python src/train_model.py
   ```

4. Start the Flask application:

   ```bash
   python app.py
   ```

5. Open the local address printed by Flask in your browser.

## Data

The primary training dataset is `data/retail_store_inventory.csv`. Additional CSV files in `data/` are retained as supplementary datasets. Check the source and license notes in the project documentation before redistributing any dataset.

## Main capabilities

- Inventory feature engineering and data validation
- Unsupervised anomaly scoring with Isolation Forest
- PCA-based representation for analysis
- Record-level explanations and suggested operational actions
- Evaluation summaries and exploratory visualizations
- A Flask interface for reviewing results and analysing uploaded inventory data

## Notes

- Run commands from the repository root so relative data and output paths resolve correctly.
- Trained artifacts are stored in `models/`; generated results are stored in `outputs/`.
- Do not commit credentials, private data, or local environment files.


## Deploy on Render

This repository includes a root-level `render.yaml` Blueprint for a Python **Web Service**. It installs the dependencies, trains the inventory model during the build, and starts Flask with Gunicorn.

### Recommended deployment

1. In Render, choose **New + → Blueprint** and connect this GitHub repository. Use the `main` branch and approve the service defined in `render.yaml`.
2. Wait for the build to finish. The build command runs `python src/train_model.py`, which creates the required files in `models/`.
3. Open the service's `onrender.com` URL. The home page is served at `/`; `/health` is the health-check endpoint.

### If you already created a Render service

Make sure it is a **Web Service**, not a Static Site. Set **Root Directory** to blank (repository root), **Build Command** to `pip install -r requirements.txt && python src/train_model.py`, and **Start Command** to `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`. Select the `main` branch and redeploy.

The model and uploaded result files are stored on the service filesystem. On Render's free ephemeral filesystem, files created at runtime can be lost when the service restarts or is redeployed; upload and analyze a fresh CSV when needed.
