# NASA Earth Climate Intelligence AI

A Streamlit research dashboard for exploring NASA GISTEMP v4 global annual temperature anomalies, comparing simple baselines with an optional LSTM, running expanding-window one-step-ahead walk-forward validation, generating experimental statistical forecasts, and optionally producing a Punjabi explanation with Gemini.

> **Important:** This is an educational statistical research tool. It is not an official NASA forecast or a comprehensive physical climate model. It does not incorporate future emissions scenarios or the full climate system. The displayed forecast band is an illustrative residual-based guide, not a calibrated confidence interval.

## Features

- Fetches the official NASA GISTEMP v4 global monthly CSV.
- Uses only years with all 12 published monthly values. A partial current year is excluded.
- Supports uploading either NASA's monthly CSV or a compact `year,anomaly` CSV.
- Displays annual anomaly history and a 10-year rolling mean.
- Compares persistence, linear trend, and optional LSTM models.
- Uses expanding-window walk-forward validation: each test-year prediction only sees earlier years.
- Reports MAE, RMSE and bias; no MAPE is used because anomalies can be zero or negative.
- Creates persistence, linear-trend, and optional recursive LSTM forecasts.
- Shows an explicitly illustrative, widening residual-based band.
- Includes CSV and English technical PDF exports.
- Optional Gemini Punjabi report. It sends only compact metrics and forecast rows after explicit user consent, not the full annual time series.

## Requirements

Recommended: Python 3.11 or 3.12.

### Baselines and dashboard only

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Add LSTM support

```bash
pip install -r requirements-ml.txt
```

TensorFlow can be a large installation. If it is unavailable, the dashboard still runs persistence and linear-trend analysis; the LSTM option will show a clear error.

### Add Gemini Punjabi reports

```bash
pip install -r requirements-ai.txt
```

Set the key as an environment variable:

```bash
# Windows PowerShell
$env:GOOGLE_API_KEY="YOUR_KEY"

# macOS/Linux
export GOOGLE_API_KEY="YOUR_KEY"
```

Or create `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "YOUR_KEY"
```

Never commit `.streamlit/secrets.toml` or an API key to GitHub. The AI page requires an explicit consent checkbox before sending compact model metrics and forecasts to Gemini.

### Full installation

```bash
pip install -r requirements-full.txt
streamlit run app.py
```

## Data source and meaning

NASA GISTEMP v4 global Land-Ocean Temperature Index (LOTI) monthly anomalies:

- Source page: https://data.giss.nasa.gov/gistemp/data_v4.html
- CSV: https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv
- Anomalies are in °C relative to the 1951–1980 reference period.
- The dashboard derives annual means from the 12 monthly columns and excludes incomplete years.
- NASA revises historical values as observational inputs are updated. Record the data file and access date for reproducibility.

## Model methodology

- **Persistence:** predicts the next year's anomaly as the most recently observed anomaly.
- **Linear Trend:** fits a simple linear regression against calendar year, refit at each validation fold.
- **LSTM:** small univariate LSTM, scaler fit only on the past data available within each fold; model refit per fold.
- **Walk-forward validation:** expanding training history; one-step-ahead predictions for the final selected test years.
- **Forecasting:** the selected model can be fit on the complete available annual series for future extrapolation.

The lowest RMSE on a short historical test window does not guarantee superior future performance. Try multiple test windows and preserve the data version to avoid overinterpreting one backtest.

## Scientific limitations

This project is an experimental univariate statistical extrapolation. It does not model greenhouse-gas pathways, aerosols, volcanic forcing, solar variability, ocean heat content, ENSO state, feedbacks, or the full coupled climate system. Do not describe its output as absolute global temperature or as an official NASA prediction. For physical climate projections, use established climate-model ensembles and scenario pathways.

## Tests

```bash
pip install pytest
pytest -q
```

The included tests cover annual CSV parsing, dropping incomplete NASA years, duplicate-year rejection, gap detection, baseline calculations, walk-forward chronology, and forecast-band widening. They do not validate TensorFlow training, the live NASA endpoint, or Gemini API access.
