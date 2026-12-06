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
