"""Optional Gemini Punjabi explanation. Only compact aggregate results are sent."""
from __future__ import annotations

import json


def generate_punjabi_report(
    api_key: str,
    metrics_rows: list[dict],
    forecast_rows: list[dict],
    selected_model: str,
    source_label: str,
    last_year: int,
) -> str:
    if not api_key or not api_key.strip():
        raise ValueError("Gemini API key ਨਹੀਂ ਦਿੱਤੀ ਗਈ।")

    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai package ਇੰਸਟਾਲ ਕਰੋ।") from exc

    # Deliberately send only small result summaries, not the full time series.
    payload = {
        "source": source_label,
        "latest_complete_year": int(last_year),
        "selected_model": selected_model,
        "validation_metrics": metrics_rows,
        "experimental_anomaly_forecast": forecast_rows,
    }
    prompt = f"""
ਤੁਸੀਂ ਇੱਕ ਵਿਗਿਆਨਕ climate-data explainer ਹੋ। ਹੇਠਾਂ ਦਿੱਤੇ JSON ਨਤੀਜਿਆਂ ਨੂੰ
ਆਮ ਬੋਲਚਾਲ ਦੀ ਸੌਖੀ ਪੰਜਾਬੀ ਵਿੱਚ ਸਮਝਾਓ।

ਨਿਯਮ:
- ਇਹ experimental statistical model ਹੈ; ਇਸ ਨੂੰ NASA ਦੀ official forecast ਨਾ ਕਹੋ।
- anomaly ਨੂੰ 1951–1980 reference period ਨਾਲੋਂ ਫਰਕ ਵਜੋਂ ਸਮਝਾਓ; absolute temperature ਨਾ ਕਹੋ।
- model validation metrics ਦੀਆਂ ਹੱਦਾਂ ਦੱਸੋ।
- forecast ਨੂੰ certainty ਜਾਂ guaranteed outcome ਵਜੋਂ ਨਾ ਦੱਸੋ।
- emissions scenarios ਜਾਂ climate impacts ਬਾਰੇ ਅਜਿਹੇ ਦਾਅਵੇ ਨਾ ਕਰੋ ਜੋ payload ਵਿੱਚ ਨਹੀਂ ਹਨ।
- 4 ਤੋਂ 6 ਛੋਟੇ ਪੰਜਾਬੀ paragraphs ਲਿਖੋ।

RESULTS JSON:
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""

    client = genai.Client(api_key=api_key.strip())
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini ਤੋਂ ਖਾਲੀ response ਆਇਆ।")
        return str(text)
    finally:
        client.close()
