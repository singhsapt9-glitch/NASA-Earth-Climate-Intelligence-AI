from __future__ import annotations

import os
from importlib.util import find_spec
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_report import generate_punjabi_report
from data import (
    NASA_GISTEMP_CSV_URL,
    NASA_SOURCE_NAME,
    DataValidationError,
    fetch_nasa_gistemp,
    find_year_gaps,
    parse_uploaded_csv,
)
from modeling import (
    ModelError,
    add_illustrative_band,
    build_forecasts,
    walk_forward_evaluate,
)
from reporting import create_pdf_report

st.set_page_config(
    page_title="Earth Climate Intelligence AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #071522 0%, #0B1B2A 100%); }
      [data-testid="stHeader"] { background: rgba(0,0,0,0); }
      [data-testid="stSidebar"] { background: #0B1B2A; }
      .hero { padding: 1.2rem 1.4rem; border: 1px solid rgba(100,180,220,.28);
              border-radius: 18px; background: linear-gradient(120deg,#102D42,#123B4A); }
      .hero h1 { margin: 0; color: #F4FBFF; letter-spacing: -.04em; }
      .hero p { color: #B9D4E2; margin: .4rem 0 0 0; }
      .tiny-note { color: #AFC2D0; font-size: .83rem; }
      div[data-testid="stMetric"] { background: rgba(17,48,68,.75); border: 1px solid rgba(120,180,210,.18);
                                    padding: 14px; border-radius: 14px; }
      .block-container { padding-top: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🌍 Earth Climate Intelligence AI</h1>
      <p>NASA GISTEMP data · Statistical time-series research · Walk-forward validation · Punjabi AI explanations</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Educational research dashboard. Forecasts are experimental statistical estimates, not official NASA projections."
)


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def cached_nasa_data() -> pd.DataFrame:
    return fetch_nasa_gistemp()


def current_key(annual: pd.DataFrame) -> tuple:
    return (
        int(annual["year"].min()),
        int(annual["year"].max()),
        len(annual),
        round(float(annual["anomaly"].sum()), 6),
    )


def show_metric_cards(annual: pd.DataFrame) -> None:
    latest = annual.iloc[-1]
    previous = annual.iloc[-2]
    decade = annual.tail(10)
    trend = np.polyfit(decade["year"], decade["anomaly"], 1)[0] * 10
    cols = st.columns(4)
    cols[0].metric("Latest complete year", f"{int(latest['year'])}")
    cols[1].metric("Latest annual anomaly", f"{latest['anomaly']:+.3f} °C")
    cols[2].metric("Change vs prior year", f"{latest['anomaly'] - previous['anomaly']:+.3f} °C")
    cols[3].metric("Last-10-year linear trend", f"{trend:+.3f} °C / decade")


def plot_history(annual: pd.DataFrame) -> go.Figure:
    frame = annual.copy()
    frame["10-year rolling mean"] = frame["anomaly"].rolling(10, min_periods=5).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=frame["year"], y=frame["anomaly"], name="Annual anomaly",
        marker_color=np.where(frame["anomaly"] >= 0, "#E58A65", "#66A9D3"),
        opacity=0.55,
    ))
    fig.add_trace(go.Scatter(
        x=frame["year"], y=frame["10-year rolling mean"],
        mode="lines", name="10-year rolling mean",
        line=dict(color="#F5D76E", width=3),
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="#9BAAB6", opacity=0.7)
    fig.update_layout(
        template="plotly_dark", height=430,
        title="Global annual temperature anomaly",
        xaxis_title="Year", yaxis_title="Anomaly (°C vs 1951–1980)",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=10, r=10, t=65, b=10),
    )
    return fig


def build_evaluation(annual, test_years, window, include_lstm, epochs):
    return walk_forward_evaluate(
        annual,
        test_years=test_years,
        window=window,
        include_lstm=include_lstm,
        epochs=epochs,
    )


with st.sidebar:
    st.markdown("## 🧭 Workspace")
    page = st.radio(
        "ਭਾਗ ਚੁਣੋ",
        ["Overview", "Data Explorer", "Model Lab", "Forecast Lab", "Punjabi AI Report", "Methodology"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("## ⚙️ Model settings")
    window = st.slider("LSTM look-back window (years)", 5, 20, 10)
    test_years = st.slider("Walk-forward test folds", 3, 12, 6)
    horizon = st.slider("Forecast horizon (years)", 1, 10, 5)
    epochs = st.slider("Maximum LSTM epochs", 10, 100, 40, step=5)
    st.caption("LSTM training is more computationally expensive than the baseline models.")
    st.divider()
    source_choice = st.radio("Data source", ["NASA online", "Upload CSV"], index=0)
    uploaded = None
    if source_choice == "Upload CSV":
        uploaded = st.file_uploader(
            "NASA monthly CSV ਜਾਂ year,anomaly CSV",
            type=["csv"],
            help="NASA official CSV ਦਾ title line ਆਪਣੇ ਆਪ handle ਕੀਤਾ ਜਾਂਦਾ ਹੈ।",
        )

annual: pd.DataFrame | None = None
source_label = NASA_SOURCE_NAME
source_status = ""

try:
    if source_choice == "Upload CSV":
        if uploaded is not None:
            annual = parse_uploaded_csv(uploaded)
            source_label = f"User-uploaded CSV ({uploaded.name})"
            source_status = "Uploaded file validated."
        else:
            st.info("Sidebar ਵਿੱਚ CSV upload ਕਰੋ ਜਾਂ Data source ਨੂੰ NASA online ਚੁਣੋ।")
    else:
        with st.spinner("NASA GISTEMP v4 data ਲੋਡ ਹੋ ਰਿਹਾ ਹੈ…"):
            annual = cached_nasa_data()
            source_status = "NASA official data downloaded and validated."
except DataValidationError as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f"Data loading error: {type(exc).__name__}. CSV upload ਕਰਕੇ ਵੀ ਕੋਸ਼ਿਸ਼ ਕਰ ਸਕਦੇ ਹੋ।")

if annual is None:
    st.stop()

signature = current_key(annual)
if st.session_state.get("data_signature") != signature:
    st.session_state["data_signature"] = signature
    st.session_state.pop("evaluation", None)
    st.session_state.pop("forecasts", None)
    st.session_state.pop("ai_report", None)

st.sidebar.success(f"{len(annual)} complete annual observations")
st.sidebar.caption(f"Coverage: {int(annual.year.min())}–{int(annual.year.max())}")

if source_status:
    st.caption(f"🟢 {source_status}  ·  Source: {source_label}")

if page == "Overview":
    st.subheader("Climate overview")
    show_metric_cards(annual)
    st.plotly_chart(plot_history(annual), use_container_width=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Latest annual observations")
        st.dataframe(annual.tail(12).sort_values("year", ascending=False), use_container_width=True, hide_index=True)
    with right:
        gaps = find_year_gaps(annual)
        st.markdown("### Data quality")
        st.write(f"**Missing years:** {len(gaps)}")
        if gaps:
            st.warning("Missing years: " + ", ".join(map(str, gaps[:20])))
        else:
            st.success("No gaps in annual series.")
        st.write("**Anomaly reference:** 1951–1980")
        st.write("**Latest complete year:** " + str(int(annual.year.max())))
        st.markdown(f"[NASA source page]({NASA_GISTEMP_CSV_URL})")
        if gaps:
            st.warning("Model Lab ਸਾਲਾਂ ਦੇ gaps ਵਾਲੀ series ਉੱਤੇ modelling ਰੋਕ ਦੇਵੇਗਾ; source data ਦੀ ਜਾਂਚ ਕਰੋ।")

elif page == "Data Explorer":
    st.subheader("Data Explorer")
    st.plotly_chart(plot_history(annual), use_container_width=True)
    start_year, end_year = st.slider(
        "Year range",
        min_value=int(annual.year.min()),
        max_value=int(annual.year.max()),
        value=(max(int(annual.year.min()), int(annual.year.max()) - 50), int(annual.year.max())),
    )
    selected = annual[annual.year.between(start_year, end_year)]
    st.dataframe(selected, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download annual data CSV",
        data=selected.to_csv(index=False).encode("utf-8"),
        file_name="gistemp_annual_anomalies.csv",
        mime="text/csv",
    )

elif page == "Model Lab":
    st.subheader("Model Laboratory")
    st.markdown(
        "ਹਰ test year ਲਈ ਮਾਡਲ ਨੂੰ ਸਿਰਫ਼ ਉਸ ਤੋਂ ਪਹਿਲਾਂ ਦੇ ਸਾਲਾਂ ਦਾ ਡਾਟਾ ਮਿਲਦਾ ਹੈ। "
        "ਇਹ expanding-window, one-step-ahead walk-forward validation ਹੈ।"
    )
    tensorflow_available = find_spec("tensorflow") is not None
    include_lstm = st.checkbox(
        "Include LSTM (TensorFlow required)",
        value=tensorflow_available,
        help=(
            "TensorFlow ਮਿਲ ਗਿਆ ਹੈ; LSTM validation ਚੱਲੇਗੀ."
            if tensorflow_available
            else "TensorFlow ਨਹੀਂ ਮਿਲਿਆ। LSTM ਲਈ `pip install -r requirements-ml.txt` ਚਲਾਓ।"
        ),
    )
    if not tensorflow_available:
        st.info("TensorFlow ਇਸ environment ਵਿੱਚ ਨਹੀਂ ਹੈ। Persistence ਅਤੇ Linear Trend models ਫਿਰ ਵੀ ਚੱਲਣਗੇ।")
    if st.button("🧪 Run walk-forward evaluation", type="primary"):
        try:
            with st.spinner("Chronological folds train ਅਤੇ evaluate ਹੋ ਰਹੇ ਹਨ…"):
                metrics, predictions = build_evaluation(
                    annual, test_years, window, include_lstm, epochs
                )
            st.session_state["evaluation"] = {
                "signature": signature,
                "metrics": metrics,
                "predictions": predictions,
            }
            st.session_state.pop("forecasts", None)
            st.success("Walk-forward evaluation ਪੂਰੀ ਹੋ ਗਈ।")
        except ModelError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")

    evaluation = st.session_state.get("evaluation")
    if evaluation and evaluation.get("signature") == signature:
        metrics = evaluation["metrics"]
        predictions = evaluation["predictions"]
        best = str(metrics.iloc[0]["Model"])
        cols = st.columns(3)
        cols[0].metric("Lowest holdout RMSE", best)
        cols[1].metric("RMSE", f"{metrics.iloc[0]['RMSE']:.3f} °C")
        cols[2].metric("MAE", f"{metrics.iloc[0]['MAE']:.3f} °C")
        st.markdown("### Model comparison")
        st.dataframe(metrics.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "Bias": "{:+.3f}"}), use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=predictions.year, y=predictions.actual, mode="lines+markers", name="Actual"))
        for col in [c for c in predictions.columns if c not in {"year", "actual"}]:
            fig.add_trace(go.Scatter(x=predictions.year, y=predictions[col], mode="lines+markers", name=col))
        fig.update_layout(template="plotly_dark", height=400, title="Walk-forward predictions vs actual", xaxis_title="Year", yaxis_title="Anomaly (°C)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Lowest RMSE means best only on this selected historical test window; it does not guarantee future accuracy.")
        st.download_button(
            "⬇️ Download validation predictions",
            predictions.to_csv(index=False).encode("utf-8"),
            file_name="walk_forward_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Model comparison ਦੇਖਣ ਲਈ ਉੱਪਰ evaluation ਚਲਾਓ।")

elif page == "Forecast Lab":
    st.subheader("Experimental forecast lab")
    evaluation = st.session_state.get("evaluation")
    if not evaluation or evaluation.get("signature") != signature:
        st.warning("ਪਹਿਲਾਂ Model Lab ਵਿੱਚ walk-forward evaluation ਚਲਾਓ। Forecast uncertainty band validation residuals ਤੋਂ ਬਣਦਾ ਹੈ।")
    else:
        metrics = evaluation["metrics"]
        predictions = evaluation["predictions"]
        available_models = metrics["Model"].tolist()
        default_model = str(metrics.iloc[0]["Model"])
        selected_model = st.selectbox("Forecast model", available_models, index=available_models.index(default_model))
        if st.button("🔮 Generate forecast", type="primary"):
            try:
                with st.spinner("Models ਪੂਰੇ annual series ਉੱਤੇ fit ਹੋ ਰਹੇ ਹਨ…"):
                    forecasts = build_forecasts(
                        annual, horizon=horizon, window=window,
                        epochs=max(epochs, 40), include_lstm=("LSTM" in available_models)
                    )
                    forecasts = add_illustrative_band(forecasts, selected_model, predictions)
                st.session_state["forecasts"] = {
                    "signature": signature,
                    "data": forecasts,
                    "selected_model": selected_model,
                }
                st.success("Experimental forecast ਤਿਆਰ ਹੈ।")
            except ModelError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Forecast failed: {type(exc).__name__}: {exc}")

        forecast_state = st.session_state.get("forecasts")
        if forecast_state and forecast_state.get("signature") == signature:
            forecast = forecast_state["data"]
            selected_model = forecast_state["selected_model"]
            latest_year = int(annual.year.max())
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=forecast.year, y=forecast.illustrative_upper,
                mode="lines", line=dict(width=0), showlegend=False,
                name="Illustrative upper",
            ))
            fig.add_trace(go.Scatter(
                x=forecast.year, y=forecast.illustrative_lower,
                mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor="rgba(69, 169, 205, 0.20)",
                name="Illustrative uncertainty band",
            ))
            fig.add_trace(go.Scatter(
                x=annual.year, y=annual.anomaly,
                mode="lines", name="Historical anomaly",
                line=dict(color="#E7E8EA", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=forecast.year, y=forecast[selected_model],
                mode="lines+markers", name=f"{selected_model} forecast",
                line=dict(color="#F5D76E", width=3, dash="dash"),
            ))
            fig.add_vline(x=latest_year + 0.5, line_dash="dot", line_color="#F5D76E")
            fig.update_layout(
                template="plotly_dark", height=480,
                title=f"Experimental anomaly forecast — {selected_model}",
                xaxis_title="Year", yaxis_title="Anomaly (°C vs 1951–1980)",
            )
            st.plotly_chart(fig, use_container_width=True)
            cols = st.columns(3)
            cols[0].metric("Last observed year", str(latest_year))
            cols[1].metric("First forecast year", str(int(forecast.year.iloc[0])))
            cols[2].metric("Validation RMSE", f"{float(forecast.validation_rmse.iloc[0]):.3f} °C")
            display_cols = ["year", selected_model, "illustrative_lower", "illustrative_upper"]
            st.dataframe(forecast[display_cols].rename(columns={
                "year": "Year", selected_model: "Forecast anomaly (°C)",
                "illustrative_lower": "Illustrative lower", "illustrative_upper": "Illustrative upper"
            }).style.format({
                "Forecast anomaly (°C)": "{:+.3f}",
                "Illustrative lower": "{:+.3f}",
                "Illustrative upper": "{:+.3f}",
            }), use_container_width=True, hide_index=True)
            st.warning(
                "Band ਸਿਰਫ਼ validation RMSE × √forecast horizon ਤੋਂ ਬਣਿਆ illustrative guide ਹੈ; "
                "ਇਹ calibrated 80%/95% confidence interval ਨਹੀਂ ਹੈ।"
            )
            st.download_button(
                "⬇️ Download forecast CSV",
                forecast.to_csv(index=False).encode("utf-8"),
                file_name="experimental_anomaly_forecast.csv",
                mime="text/csv",
            )
            pdf = create_pdf_report(
                annual,
                metrics=metrics,
                forecast=forecast,
                selected_model=selected_model,
                source_label=source_label,
            )
            st.download_button(
                "📄 Download research PDF report (English)",
                data=pdf,
                file_name="earth_climate_intelligence_report.pdf",
                mime="application/pdf",
            )

elif page == "Punjabi AI Report":
    st.subheader("Gemini Punjabi Research Assistant")
    st.info("AI ਨੂੰ ਸਿਰਫ਼ model metrics ਅਤੇ forecast summary ਭੇਜੀ ਜਾਵੇਗੀ—ਪੂਰੀ historical time series ਨਹੀਂ।")
    evaluation = st.session_state.get("evaluation")
    forecast_state = st.session_state.get("forecasts")
    if not evaluation or evaluation.get("signature") != signature:
        st.warning("ਪਹਿਲਾਂ Model Lab ਵਿੱਚ validation ਚਲਾਓ।")
    elif not forecast_state or forecast_state.get("signature") != signature:
        st.warning("ਪਹਿਲਾਂ Forecast Lab ਵਿੱਚ forecast ਬਣਾਓ।")
    else:
        agree = st.checkbox("ਮੈਂ ਸਹਿਮਤ ਹਾਂ ਕਿ ਹੇਠਾਂ ਦਿੱਤੇ aggregate results Gemini API ਨੂੰ ਭੇਜੇ ਜਾਣ।")
        api_key = st.text_input(
            "Gemini API key (ਜਾਂ GOOGLE_API_KEY environment / Streamlit secret ਵਰਤੋ)",
            type="password",
        )
        if not api_key:
            try:
                api_key = st.secrets.get("GOOGLE_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
            except Exception:
                api_key = os.getenv("GOOGLE_API_KEY", "")
        if st.button("✨ ਪੰਜਾਬੀ ਰਿਪੋਰਟ ਬਣਾਓ", type="primary", disabled=not agree):
            try:
                with st.spinner("Gemini ਸੌਖੀ ਪੰਜਾਬੀ ਵਿੱਚ ਰਿਪੋਰਟ ਤਿਆਰ ਕਰ ਰਿਹਾ ਹੈ…"):
                    report_text = generate_punjabi_report(
                        api_key=api_key,
                        metrics_rows=evaluation["metrics"].round(4).to_dict(orient="records"),
                        forecast_rows=forecast_state["data"].round(4).to_dict(orient="records"),
                        selected_model=forecast_state["selected_model"],
                        source_label=source_label,
                        last_year=int(annual.year.max()),
                    )
                st.session_state["ai_report"] = report_text
            except Exception as exc:
                st.error(f"Gemini report ਨਹੀਂ ਬਣੀ: {type(exc).__name__}: {exc}")
        if st.session_state.get("ai_report"):
            st.markdown("### ਪੰਜਾਬੀ Climate Research Report")
            st.markdown(st.session_state["ai_report"])
            st.download_button(
                "⬇️ Download Punjabi report (.txt)",
                data=st.session_state["ai_report"].encode("utf-8"),
                file_name="punjabi_climate_research_report.txt",
                mime="text/plain",
            )

elif page == "Methodology":
    st.subheader("Methodology, assumptions & limitations")
    st.markdown("""
    **Dataset**
    - NASA GISTEMP v4 global Land-Ocean Temperature Index (LOTI).
    - Monthly anomalies are relative to the 1951–1980 reference period.
    - The application averages only years with all 12 monthly values; a partial current year is excluded.

    **Models**
    - Persistence baseline: next year equals the last observed anomaly.
    - Linear trend: expanding-window linear regression against calendar year.
    - LSTM: small univariate recurrent model trained only on observations available before each test year.

    **Validation**
    - Expanding-window one-step-ahead walk-forward evaluation.
    - MAE, RMSE and bias are reported on held-out historical years.
    - The model with the lowest RMSE on this short test window is not guaranteed to be best in the future.

    **Important scientific limitation**
    - This is statistical extrapolation, not a comprehensive physical climate model.
    - It does not include future greenhouse-gas emissions pathways, ocean heat content, aerosols, volcanic forcing, solar variability, or the full climate system.
    - Forecast bands are illustrative residual-based guides, not calibrated probability intervals.
    - Do not describe outputs as official NASA predictions or as absolute global temperature.

    **Reproducibility**
    - The source is fetched at runtime and cached for one hour.
    - NASA revises historical estimates as source data are updated. Save the downloaded annual CSV and record the access date when reproducing a run.
    """)
    st.markdown(f"**Official source:** [{NASA_SOURCE_NAME}]({NASA_GISTEMP_CSV_URL})")

st.divider()
st.caption(
    f"Research prototype · Data source: {source_label} · App run: "
    f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Not investment or official climate advice."
)
