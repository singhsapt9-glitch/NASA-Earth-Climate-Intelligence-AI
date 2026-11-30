# NASA Earth Climate Intelligence AI — ਪੰਜਾਬੀ ਗਾਈਡ

ਇਹ Streamlit dashboard NASA GISTEMP v4 ਦੇ global annual temperature anomalies ਦੀ ਜਾਂਚ, ਸਧਾਰਨ baseline models ਅਤੇ optional LSTM ਦੀ ਤੁਲਨਾ, walk-forward testing ਅਤੇ experimental forecasts ਲਈ ਹੈ।

## ਚਲਾਉਣ ਦਾ ਤਰੀਕਾ

Python 3.11 ਜਾਂ 3.12 ਦੀ ਸਿਫ਼ਾਰਸ਼ ਹੈ। ਪਹਿਲਾਂ project folder ਵਿੱਚ terminal ਖੋਲ੍ਹੋ:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Dashboard ਦੀਆਂ ਮੁੱਢਲੀਆਂ ਲੋੜਾਂ:

```bash
pip install -r requirements.txt
streamlit run app.py
```

LSTM ਵੀ ਚਲਾਉਣ ਲਈ:

```bash
pip install -r requirements-ml.txt
```

Gemini Punjabi report ਲਈ:

```bash
pip install -r requirements-ai.txt
```

Gemini key ਨੂੰ `GOOGLE_API_KEY` environment variable ਜਾਂ `.streamlit/secrets.toml` ਵਿੱਚ ਰੱਖੋ। API key GitHub ਉੱਤੇ upload ਨਾ ਕਰੋ। Gemini page ਉੱਤੇ consent checkbox tick ਕਰਨ ਤੋਂ ਬਾਅਦ ਹੀ compact metrics ਅਤੇ forecast summary ਭੇਜੇ ਜਾਂਦੇ ਹਨ।

## Dashboard ਦੇ ਭਾਗ

1. **Overview:** ਤਾਜ਼ਾ complete annual anomaly, historical chart ਅਤੇ data quality।
2. **Data Explorer:** year range filter ਅਤੇ annual CSV download।
3. **Model Lab:** persistence, linear trend ਅਤੇ optional LSTM ਦੀ walk-forward validation।
4. **Forecast Lab:** ਭਵਿੱਖ ਦੇ anomaly estimates, illustrative uncertainty guide ਅਤੇ PDF/CSV export।
5. **Punjabi AI Report:** Gemini ਤੋਂ ਆਸਾਨ ਪੰਜਾਬੀ ਵਿੱਚ research explanation।
6. **Methodology:** data, models ਅਤੇ limitations ਦੀ ਜਾਣਕਾਰੀ।

## ਜ਼ਰੂਰੀ ਵਿਗਿਆਨਕ ਸਾਵਧਾਨੀ

NASA GISTEMP LOTI values 1951–1980 ਦੇ reference average ਨਾਲੋਂ temperature anomaly ਹਨ; ਇਹ absolute global temperature ਨਹੀਂ ਹਨ। App ਸਿਰਫ਼ 12 ਮਹੀਨਿਆਂ ਵਾਲੇ complete years ਨੂੰ annual average ਵਿੱਚ ਲੈਂਦੀ ਹੈ।

LSTM ਜਾਂ linear forecast ਨੂੰ NASA ਦੀ official prediction ਨਾ ਕਹੋ। ਇਹ project emissions scenarios, ocean heat content ਅਤੇ ਪੂਰੇ climate system ਨੂੰ model ਨਹੀਂ ਕਰਦਾ। Forecast band residual-based illustrative range ਹੈ, calibrated confidence interval ਨਹੀਂ।

## Tests ਚਲਾਓ

```bash
pip install pytest
pytest -q
```
