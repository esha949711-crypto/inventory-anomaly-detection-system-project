from pathlib import Path
import sys
import os
import json
import io
import tempfile
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
# Keep the Flask entry point at the repository root while loading application
# modules from src/.
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import engineer_features, validate_columns, FEATURE_COLUMNS, REQUIRED_COLUMNS
from anomaly_detection import score_models, explain_record, recommend_action
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY') or os.urandom(32)
app.config['MAX_CONTENT_LENGTH'] = (4 if os.environ.get('VERCEL') else 16) * 1024 * 1024
app.config['TEMPLATES_AUTO_RELOAD'] = True
MODEL_DIR = ROOT / 'models'
if os.environ.get('VERCEL'):
    # Vercel Functions have a read-only application directory; use /tmp for
    # request-time uploads and generated results instead of writing beside app.py.
    RUNTIME_DIR = Path(tempfile.gettempdir()) / 'inventory-intelligence'
    OUTPUT_DIR = RUNTIME_DIR / 'outputs'
    UPLOAD_DIR = RUNTIME_DIR / 'uploads'
else:
    OUTPUT_DIR = ROOT / 'outputs'
    UPLOAD_DIR = ROOT / 'uploads'
for p in [OUTPUT_DIR, UPLOAD_DIR]:
    p.mkdir(parents=True, exist_ok=True)


def artifacts():
    required = [MODEL_DIR/'preprocessing.pkl', MODEL_DIR/'models.pkl', MODEL_DIR/'metadata.json']
    if not all(p.exists() for p in required): raise FileNotFoundError('Model artifacts are missing. Run python src/train_model.py from the repository root first.')
    return joblib.load(required[0]), joblib.load(required[1]), json.loads(required[2].read_text())


def current_results():
    path = OUTPUT_DIR / 'current_results.csv'
    if not path.exists(): path = OUTPUT_DIR / 'anomaly_results.csv'
    if not path.exists(): return pd.DataFrame()
    return pd.read_csv(path)


def view_rows(df, limit=200):
    if df.empty: return []
    out = df.copy()
    if 'Date' in out:
        out['Date'] = pd.to_datetime(out['Date'], errors='coerce').dt.strftime('%Y-%m-%d')
    if limit is not None:
        out = out.head(limit)
    return out.replace({np.nan: None}).to_dict('records')


def summary(df):
    if df.empty: return {'total':0,'normal':0,'anomalies':0,'pct':0,'avg_stock':0,'avg_sales':0,'avg_turnover':0}
    anomaly = df.get('Status', pd.Series(dtype=str)).eq('ANOMALY')
    average = lambda column: round(float(df[column].mean()), 2) if column in df else 0
    return {'total':len(df),'normal':int((~anomaly).sum()),'anomalies':int(anomaly.sum()),'pct':round(float(anomaly.mean()*100),2),'avg_stock':average('Inventory Level'),'avg_sales':average('Units Sold'),'avg_turnover':average('Inventory_Turnover')}


def analyzed_features(df):
    if df.empty or 'Features Analyzed' not in df:
        return []
    saved = str(df['Features Analyzed'].iloc[0])
    try:
        features = json.loads(saved)
        if isinstance(features, list) and all(isinstance(item, str) for item in features):
            return features
    except json.JSONDecodeError:
        pass
    return [column.strip() for column in saved.split(',') if column.strip()]


def source_columns(df):
    if 'Source Columns' in df:
        try:
            columns = json.loads(str(df['Source Columns'].iloc[0]))
            if isinstance(columns, list) and all(isinstance(item, str) for item in columns):
                return [column for column in columns if column in df]
        except (json.JSONDecodeError, IndexError):
            pass
    if set(REQUIRED_COLUMNS).issubset(df.columns):
        return [column for column in REQUIRED_COLUMNS if column in df]
    generated = {
        'anomaly_score', 'isolation_forest_score', 'pca_1', 'pca_2',
        'Anomaly Score', 'Status', 'Key Indicators', 'Recommended Action',
        'Analysis Type', 'Features Analyzed', 'Source Columns', 'Detection Threshold',
    }
    return [column for column in df.columns if column not in generated]


def result_table_columns(df):
    hidden = {
        'anomaly_score', 'isolation_forest_score', 'pca_1', 'pca_2',
        'Key Indicators', 'Recommended Action', 'Analysis Type',
        'Features Analyzed', 'Source Columns', 'Detection Threshold',
    }
    columns = [column for column in source_columns(df) if column not in hidden]
    return columns + [column for column in ('Anomaly Score', 'Status') if column in df and column not in columns]


def paged_rows(df, page, page_size):
    start = (page - 1) * page_size
    page_df = df.iloc[start:start + page_size]
    rows = view_rows(page_df, limit=None)
    for row, row_index in zip(rows, page_df.index):
        row['_row_id'] = int(row_index)
        row['_row_number'] = int(row_index) + 1
    return rows


def chart_sample_indices(length, limit=3000):
    if length <= limit:
        return np.arange(length)
    return np.linspace(0, length - 1, num=limit, dtype=int)


def normalized_inventory_columns(df):
    canonical = {column.casefold(): column for column in REQUIRED_COLUMNS}
    out = df.copy()
    out.columns = [
        canonical.get(str(column).strip().lstrip('\ufeff').casefold(), str(column).strip().lstrip('\ufeff'))
        for column in out.columns
    ]
    return out


def score_distribution(scores):
    values = pd.to_numeric(scores, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    counts, _ = np.histogram(values, bins=np.linspace(0, 1, 11))
    return counts.tolist()


def score_distribution_by_status(df):
    bins = np.linspace(0, 1, 11)
    scores = pd.to_numeric(df['Anomaly Score'], errors='coerce')
    valid = scores.between(0, 1) & df['Status'].isin(['NORMAL', 'ANOMALY'])
    distributions = {}
    for status in ('NORMAL', 'ANOMALY'):
        values = scores[valid & df['Status'].eq(status)]
        counts, _ = np.histogram(values, bins=bins)
        distributions[status.lower()] = counts.tolist()
    return distributions


def finite_chart_values(series, limit=3000):
    indices = chart_sample_indices(len(series), limit)
    values = pd.to_numeric(series.iloc[indices], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return values.astype(object).where(values.notna(), None).tolist()


def generic_feature_chart(df, feature):
    indices = chart_sample_indices(len(df))
    return {
        'feature_name': feature,
        'feature_values': finite_chart_values(df[feature].iloc[indices], limit=len(indices)),
        'feature_status': df['Status'].iloc[indices].tolist(),
        'feature_rows': (indices + 1).tolist(),
    }


def generic_column_summary(df, features):
    source = source_columns(df)
    summary = []
    for column in source:
        values = df[column]
        date_like = any(token in column.casefold() for token in ('date', 'time', 'timestamp'))
        summary.append({
            'name': column,
            'kind': 'Numeric · used for scoring' if column in features else ('Date · context' if date_like else 'Context · not scored'),
            'missing': int(values.isna().sum()),
            'unique': int(values.nunique(dropna=True)),
        })
    return summary


def generic_group_chart(df):
    columns = source_columns(df)
    excluded = set(analyzed_features(df))
    for column in columns:
        values = df[column]
        if column in excluded or pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
            continue
        categories = values.fillna('Missing').astype(str)
        counts = categories.value_counts()
        if 2 <= len(counts) <= 20:
            grouped = pd.DataFrame({'category': categories, 'anomaly': df['Status'].eq('ANOMALY')})
            rates = grouped.groupby('category', sort=False).agg(records=('anomaly', 'size'), anomalies=('anomaly', 'sum'))
            rates['rate'] = (rates['anomalies'] / rates['records'] * 100).round(2)
            rates = rates.sort_values('rate', ascending=False).head(12)
            return {
                'category_name': column,
                'category_labels': rates.index.tolist(),
                'category_values': rates['rate'].tolist(),
                'category_records': rates['records'].tolist(),
                'category_anomalies': rates['anomalies'].tolist(),
            }
    return {'category_name': None, 'category_labels': [], 'category_values': [], 'category_records': [], 'category_anomalies': []}


def generic_date_chart(df):
    candidates = [
        column for column in source_columns(df)
        if any(token in column.casefold() for token in ('date', 'time', 'timestamp'))
    ]
    for column in candidates:
        dates = pd.to_datetime(df[column], errors='coerce')
        valid = dates.notna()
        if valid.mean() < 0.8:
            continue
        grouped = pd.DataFrame({'date': dates[valid].dt.date, 'anomaly': df.loc[valid, 'Status'].eq('ANOMALY')})
        daily = grouped.groupby('date').agg(records=('anomaly', 'size'), anomalies=('anomaly', 'sum')).tail(30)
        return {
            'date_name': column,
            'trend_labels': [value.isoformat() for value in daily.index],
            'trend_values': (daily['anomalies'] / daily['records'] * 100).round(2).tolist(),
            'trend_anomalies': daily['anomalies'].astype(int).tolist(),
            'trend_records': daily['records'].astype(int).tolist(),
        }
    year_column = next((column for column in source_columns(df) if column.casefold() == 'year'), None)
    month_column = next((column for column in source_columns(df) if column.casefold() == 'month'), None)
    if year_column and month_column:
        years = pd.to_numeric(df[year_column], errors='coerce')
        months = pd.to_numeric(df[month_column], errors='coerce')
        valid = years.between(1900, 2200) & months.between(1, 12)
        if valid.any():
            dates = pd.to_datetime(
                {'year': years[valid], 'month': months[valid], 'day': 1},
                errors='coerce',
            )
            usable = dates.notna()
            grouped = pd.DataFrame({
                'date': dates[usable].dt.to_period('M').dt.to_timestamp(),
                'anomaly': df.loc[dates.index[usable], 'Status'].eq('ANOMALY'),
            })
            monthly = grouped.groupby('date').agg(
                records=('anomaly', 'size'),
                anomalies=('anomaly', 'sum'),
            ).tail(30)
            return {
                'date_name': f'{year_column} + {month_column}',
                'trend_labels': [value.strftime('%Y-%m') for value in monthly.index],
                'trend_values': (monthly['anomalies'] / monthly['records'] * 100).round(2).tolist(),
                'trend_anomalies': monthly['anomalies'].astype(int).tolist(),
                'trend_records': monthly['records'].astype(int).tolist(),
            }
    return {'date_name': None, 'trend_labels': [], 'trend_values': [], 'trend_anomalies': [], 'trend_records': []}


def chart_data(df, threshold=None):
    if df.empty: return {}
    anomaly = df[df['Status']=='ANOMALY']
    score_bins_by_status = score_distribution_by_status(df)
    if 'Analysis Type' in df and df['Analysis Type'].eq('Generic numeric CSV').any():
        features = analyzed_features(df)
        feature = next((column for column in features if column in df), None)
        saved_threshold = df['Detection Threshold'].dropna() if 'Detection Threshold' in df else pd.Series(dtype=float)
        if not saved_threshold.empty:
            threshold = float(saved_threshold.iloc[0])
        elif threshold is None:
            threshold = float(df['Anomaly Score'].quantile(0.95))
        data = {
            'status':[int((df['Status']=='NORMAL').sum()), int((df['Status']=='ANOMALY').sum())],
            'scores':df['Anomaly Score'].iloc[chart_sample_indices(len(df))].round(3).tolist(),
            'score_rows':(chart_sample_indices(len(df)) + 1).tolist(),
            'score_bins':score_distribution(df['Anomaly Score']),
            'score_bins_normal':score_bins_by_status['normal'],
            'score_bins_anomaly':score_bins_by_status['anomaly'],
            'threshold':round(float(threshold), 4),
            'features':features,
            'column_summary':generic_column_summary(df, features),
        }
        data.update(generic_group_chart(df))
        data.update(generic_date_chart(df))
        if feature:
            data.update(generic_feature_chart(df, feature))
        return data
    product = anomaly.groupby('Product ID').size().sort_values(ascending=False).head(8) if 'Product ID' in anomaly else pd.Series(dtype=int)
    store = anomaly.groupby('Store ID').size().sort_values(ascending=False).head(8) if 'Store ID' in anomaly else pd.Series(dtype=int)
    if 'Date' in df:
        dates = pd.to_datetime(df['Date'], errors='coerce')
        dated = df.assign(_date=dates).dropna(subset=['_date'])
        date = dated.groupby('_date').agg(records=('Status', 'size'), anomalies=('Status', lambda values: values.eq('ANOMALY').sum())).tail(30)
    else:
        date = pd.DataFrame(columns=['records', 'anomalies'])
    indices = chart_sample_indices(len(df))
    threshold = threshold if threshold is not None else (
        float(df['Detection Threshold'].dropna().iloc[0])
        if 'Detection Threshold' in df and df['Detection Threshold'].notna().any()
        else None
    )
    return {
        'status':[int((df['Status']=='NORMAL').sum()), int((df['Status']=='ANOMALY').sum())],
        'scores':df['Anomaly Score'].tolist(),
        'score_bins':score_distribution(df['Anomaly Score']),
        'score_bins_normal':score_bins_by_status['normal'],
        'score_bins_anomaly':score_bins_by_status['anomaly'],
        'threshold':round(float(threshold), 4) if threshold is not None else None,
        'product_labels':product.index.tolist(),
        'product_values':product.tolist(),
        'store_labels':store.index.tolist(),
        'store_values':store.tolist(),
        'trend_labels':[str(value) for value in date.index],
        'trend_values':(date['anomalies'] / date['records'] * 100).round(2).tolist(),
        'trend_anomalies':date['anomalies'].astype(int).tolist(),
        'trend_records':date['records'].astype(int).tolist(),
        'sales_stock':{
            'sales':finite_chart_values(df['Units Sold'].iloc[indices], limit=len(indices)) if 'Units Sold' in df else [],
            'stock':finite_chart_values(df['Inventory Level'].iloc[indices], limit=len(indices)) if 'Inventory Level' in df else [],
            'status':df['Status'].iloc[indices].tolist(),
        },
        'column_summary':generic_column_summary(df, FEATURE_COLUMNS),
    }


def run_generic_inference(raw):
    """Fit a dataset-specific detector using the upload's varying numeric fields."""
    df = raw.copy()
    df.columns = [str(column).strip().lstrip('\ufeff') for column in df.columns]
    reserved = {
        'anomaly_score', 'isolation_forest_score', 'pca_1', 'pca_2',
        'Anomaly Score', 'Status', 'Key Indicators', 'Recommended Action',
        'Analysis Type', 'Features Analyzed', 'Source Columns',
    }
    rename = {}
    for column in df.columns:
        if column in reserved:
            candidate = f'Uploaded {column}'
            while candidate in df.columns or candidate in reserved:
                candidate = f'Uploaded {candidate}'
            rename[column] = candidate
    df = df.rename(columns=rename)
    original_columns = df.columns.tolist()
    numeric = pd.DataFrame(index=df.index)
    feature_columns = []
    for column in original_columns:
        name = column.casefold().replace('_', ' ').strip()
        is_identifier = (
            name in {'id', 'identifier', 'index', 'serial', 'zipcode', 'postal code'}
            or name.endswith((' id', ' identifier'))
            or column.endswith('ID')
        )
        if is_identifier:
            continue
        parsed = pd.to_numeric(df[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        available = df[column].notna()
        if not available.any() or parsed[available].notna().mean() < 0.9 or parsed.nunique(dropna=True) <= 1:
            continue
        numeric[column] = parsed
        feature_columns.append(column)
    if len(df) < 2:
        raise ValueError('At least two rows are required for anomaly detection.')
    if not feature_columns:
        raise ValueError('No varying numeric columns were found. This generic mode analyzes numeric columns only.')

    values = numeric[feature_columns]
    transformed = RobustScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(values))
    model = IsolationForest(n_estimators=200, contamination='auto', random_state=42, n_jobs=-1).fit(transformed)
    raw_scores = -model.score_samples(transformed)
    lower, upper = np.percentile(raw_scores, [1, 99])
    scores = np.clip((raw_scores - lower) / (upper - lower + 1e-9), 0, 1)
    threshold = float(np.quantile(scores, 0.95))

    df['anomaly_score'] = scores
    df['Anomaly Score'] = np.round(scores, 6)
    df['Status'] = np.where(scores >= threshold, 'ANOMALY', 'NORMAL')
    df['Key Indicators'] = 'Unusual relative to the numeric patterns in this uploaded file.'
    df['Recommended Action'] = 'Review this row and verify its numeric values with the data owner.'
    df['Analysis Type'] = 'Generic numeric CSV'
    df['Features Analyzed'] = json.dumps(feature_columns)
    df['Source Columns'] = json.dumps(original_columns)
    df['Detection Threshold'] = threshold
    return df, threshold


def run_inference(raw, threshold=None):
    pre, models, metadata = artifacts()
    df = engineer_features(raw)
    X = pre.transform(df[FEATURE_COLUMNS])
    scores = score_models(models, X)
    threshold = float(threshold if threshold is not None else metadata['threshold'])
    for k,v in scores.items(): df[k] = v
    df['Anomaly Score'] = df['anomaly_score'].round(6)
    df['Status'] = np.where(df['anomaly_score'] >= threshold, 'ANOMALY', 'NORMAL')
    df['Key Indicators'] = df.apply(explain_record, axis=1)
    df['Recommended Action'] = df.apply(recommend_action, axis=1)
    # Derived turnover is a clear, project-specific KPI.
    df['Inventory_Turnover'] = (df['Units Sold'] / df['Inventory Level'].replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).fillna(0)
    df['Source Columns'] = json.dumps([str(column) for column in raw.columns])
    df['Detection Threshold'] = threshold
    df.to_csv(OUTPUT_DIR/'current_results.csv', index=False)
    return df, threshold

@app.context_processor
def inject(): return {'project_name':'Inventory Intelligence','source_url':'https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset'}

@app.route('/health')
def health():
    """Lightweight HTTP health check used by Render."""
    return jsonify({'status': 'ok', 'service': 'inventory-intelligence'}), 200


@app.route('/')
@app.route('/home')
@app.route('/index.html')
def index():
    df = current_results()
    try:
        meta = artifacts()[2]
    except FileNotFoundError:
        # Generic CSV analyses do not require the saved inventory model.
        meta = {}
    return render_template('index.html', summary=summary(df), meta=meta)

@app.route('/dashboard')
def dashboard():
    df = current_results()
    if df.empty:
        flash('Upload a CSV dataset to create your first dashboard.', 'warning')
        return redirect(url_for('index'))
    generic = 'Analysis Type' in df and df['Analysis Type'].eq('Generic numeric CSV').any()
    if generic:
        meta = {}
    else:
        try:
            meta = artifacts()[2]
        except FileNotFoundError as e:
            flash(str(e), 'danger')
            return redirect(url_for('index'))
    features = analyzed_features(df) if generic else []
    charts = chart_data(df, meta.get('threshold') if not generic else None)
    return render_template('dashboard.html', summary=summary(df), charts=charts, meta=meta, generic=generic, features=features)


@app.route('/dashboard/feature-data')
def dashboard_feature_data():
    df = current_results()
    feature = request.args.get('feature', '')
    if df.empty or 'Analysis Type' not in df or not df['Analysis Type'].eq('Generic numeric CSV').any():
        return jsonify(error='No generic CSV analysis is currently available.'), 404
    if feature not in analyzed_features(df) or feature not in df:
        return jsonify(error='That feature is not available in the current analysis.'), 400
    return jsonify(generic_feature_chart(df, feature))

@app.route('/anomalies')
def anomalies():
    df=current_results()
    if not df.empty:
        # This page is specifically the anomaly review queue by default.
        # Pass ?status=all to inspect every record, or ?status=NORMAL to review normal rows.
        selected_status = request.args.get('status', 'ANOMALY').strip().upper()
        if selected_status in {'ANOMALY', 'NORMAL'} and 'Status' in df:
            df = df[df['Status'].astype(str).str.upper().eq(selected_status)]
        for col in ['Product ID','Store ID','Category','Status']:
            if col == 'Status' and selected_status == 'ALL':
                continue
            val=request.args.get(col.lower().replace(' ','_'))
            if val and col in df: df=df[df[col].astype(str).eq(val)]
        try:
            minimum=float(request.args.get('min_score','0'))
            if 'Anomaly Score' in df: df=df[df['Anomaly Score']>=minimum]
        except ValueError: pass
    page_size=50
    total=len(df)
    total_pages=max(1,(total + page_size - 1)//page_size)
    try: page=int(request.args.get('page','1'))
    except ValueError: page=1
    page=min(max(page,1),total_pages)
    return render_template(
        'anomalies.html',
        rows=paged_rows(df,page,page_size),
        columns=result_table_columns(df),
        total=total,
        page=page,
        total_pages=total_pages,
        start_row=(page - 1) * page_size + 1 if total else 0,
        end_row=(page - 1) * page_size + min(page_size, total - (page - 1) * page_size),
    )

@app.route('/details/<int:row_id>')
def details(row_id):
    df=current_results()
    # Table row IDs preserve the original CSV index after filtering (e.g. anomalies only).
    if row_id not in df.index:
        flash('That inventory record was not found.','warning')
        return redirect(url_for('anomalies'))
    return render_template(
        'details.html',
        row=df.loc[row_id].to_dict(),
        columns=result_table_columns(df),
        row_id=row_id,
    )

@app.route('/upload', methods=['GET','POST'])
def upload():
    if request.method=='POST':
        file=request.files.get('file')
        if not file or not file.filename.lower().endswith('.csv'): flash('Please choose a valid CSV file.','danger'); return redirect(url_for('upload'))
        name=secure_filename(file.filename)
        path=UPLOAD_DIR/name; file.save(path)
        try:
            raw=pd.read_csv(path)
            raw=normalized_inventory_columns(raw)
            if raw.columns.duplicated().any():
                raise ValueError('The CSV has duplicate column names after trimming whitespace and normalizing inventory headers.')
            missing=validate_columns(raw)
            if not missing:
                df, threshold=run_inference(raw)
                message=f'Inventory analysis complete: {len(df):,} records scored with the saved model at threshold {threshold:.3f}.'
            else:
                df, threshold=run_generic_inference(raw)
                df.to_csv(OUTPUT_DIR/'current_results.csv', index=False)
                feature_count=len(analyzed_features(df))
                message=(f'Generic analysis complete: {len(df):,} rows scored using {feature_count} numeric columns. '
                         f'A new model was fitted to this file; scores are relative to this upload only '
                         f'(95th-percentile threshold {threshold:.3f}).')
            flash(message,'success'); return redirect(url_for('results'))
        except Exception as exc: flash('The CSV could not be analyzed safely: ' + str(exc),'danger'); return redirect(url_for('upload'))
    return render_template('upload.html')

@app.route('/analyze')
def analyze():
    try: df, threshold=run_inference(pd.read_csv(ROOT/'data'/'retail_store_inventory.csv'))
    except Exception as exc: flash('Analysis failed: '+str(exc),'danger'); return redirect(url_for('index'))
    flash(f'Refreshed analysis for {len(df):,} observations using threshold {threshold:.3f}.','success'); return redirect(url_for('dashboard'))

@app.route('/results')
def results():
    df = current_results()
    page_size=50
    total=len(df)
    total_pages=max(1,(total + page_size - 1)//page_size)
    try: page=int(request.args.get('page','1'))
    except ValueError: page=1
    page=min(max(page,1),total_pages)
    return render_template(
        'results.html',
        rows=paged_rows(df,page,page_size),
        summary=summary(df),
        columns=result_table_columns(df),
        page=page,
        total_pages=total_pages,
        start_row=(page - 1) * page_size + 1 if total else 0,
        end_row=(page - 1) * page_size + min(page_size, total - (page - 1) * page_size),
    )

@app.route('/blog')
def blog(): return render_template('blog.html')

@app.route('/download')
def download():
    path=OUTPUT_DIR/'current_results.csv'
    if not path.exists(): path=OUTPUT_DIR/'anomaly_results.csv'
    if not path.exists():
        flash('There are no analysis results to download yet. Upload a CSV to begin.', 'warning')
        return redirect(url_for('upload'))
    return send_file(path, as_attachment=True, download_name='inventory_anomaly_results.csv', mimetype='text/csv')

@app.errorhandler(413)
def too_large(_):
    flash('File is too large. Please upload a CSV under 16 MB.', 'danger')
    return redirect(url_for('upload'))


@app.errorhandler(404)
def page_not_found(_error):
    return render_template('404.html'), 404

if __name__ == '__main__': app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5001)), debug=False)
