"""Train the unsupervised inventory anomaly pipeline once, then serve saved artifacts."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from feature_engineering import engineer_features
from preprocessing import build_preprocessor, transform_features
from anomaly_detection import fit_models, score_models, explain_record, recommend_action
from evaluation import evaluate, make_eda_plots

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'retail_store_inventory.csv'
MODEL_DIR = ROOT / 'models'
OUTPUT_DIR = ROOT / 'outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train(data_path=DATA_PATH):
    MODEL_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(data_path)
    df = engineer_features(raw)
    preprocessor = build_preprocessor()
    preprocessor.fit(df[__import__('feature_engineering').FEATURE_COLUMNS])
    X = transform_features(df, preprocessor)
    models = fit_models(X)
    scores = score_models(models, X)
    # A percentile threshold is configurable in the app; 95th percentile is the
    # documented default and avoids a random hard-coded cutoff.
    threshold = float(np.quantile(scores['anomaly_score'], 0.95))
    result = df.copy()
    for key, val in scores.items(): result[key] = val
    result['Anomaly Score'] = result['anomaly_score'].round(6)
    result['Status'] = np.where(result['anomaly_score'] >= threshold, 'ANOMALY', 'NORMAL')
    result['Key Indicators'] = result.apply(explain_record, axis=1)
    result['Recommended Action'] = result.apply(recommend_action, axis=1)
    result['Inventory_Turnover'] = (result['Units Sold'] / result['Inventory Level'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)
    result.to_csv(OUTPUT_DIR / 'anomaly_results.csv', index=False)
    result.to_csv(OUTPUT_DIR / 'current_results.csv', index=False)
    joblib.dump(preprocessor, MODEL_DIR / 'preprocessing.pkl')
    joblib.dump(models, MODEL_DIR / 'models.pkl')
    metadata = {
        'data_source': 'Kaggle: Retail Store Inventory Forecasting Dataset',
        'source_url': 'https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset',
        'license': 'CC0 Public Domain', 'rows': int(len(df)), 'features': list(X.shape),
        'threshold': threshold, 'threshold_percentile': 95,
        'feature_columns': list(df.columns),
        'algorithm': 'Isolation Forest',
        'model_parameters': {'n_estimators': 200, 'contamination': 'auto', 'random_state': 42},
    }
    (MODEL_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    report = evaluate(df, models, X, scores, threshold)
    plots = make_eda_plots(raw.assign(Date=pd.to_datetime(raw['Date'])))
    metadata['report'] = report; metadata['plots'] = plots
    (MODEL_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    summary = pd.DataFrame([
        ('Algorithm', metadata['algorithm']),
        ('Training records', f"{report['records']:,}"),
        ('Features', X.shape[1]),
        ('Trees', metadata['model_parameters']['n_estimators']),
        ('Contamination setting', metadata['model_parameters']['contamination']),
        ('Anomaly threshold', f"{threshold:.6f} (95th percentile)"),
        ('Anomalies detected', f"{report['anomalies']:,} ({report['anomaly_percentage']:.2f}%)"),
        ('Mean anomaly score', f"{report['mean_score']:.6f}"),
    ], columns=['Metric', 'Result'])
    print('\nTraining Summary')
    table_rows = [summary.columns.tolist()] + summary.astype(str).values.tolist()
    column_widths = [
        max(len(row[index]) for row in table_rows)
        for index in range(len(summary.columns))
    ]
    border = '+' + '+'.join('-' * (width + 2) for width in column_widths) + '+'
    print(border)
    for row_index, row in enumerate(table_rows):
        print('| ' + ' | '.join(
            value.ljust(column_widths[index])
            for index, value in enumerate(row)
        ) + ' |')
        if row_index == 0:
            print(border)
    print(border)
    print(f"\nResults saved to: {OUTPUT_DIR / 'anomaly_results.csv'}")
    return result

if __name__ == '__main__':
    train()
