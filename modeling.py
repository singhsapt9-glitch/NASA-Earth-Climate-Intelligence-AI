"""Time-series baselines, walk-forward evaluation and experimental forecasts."""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler


class ModelError(RuntimeError):
    """Raised when a model cannot be trained or evaluated."""


def _validate_series(years, values) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(years, dtype=float).reshape(-1)
    y = np.asarray(values, dtype=float).reshape(-1)
    if len(x) != len(y):
        raise ValueError("Years ਅਤੇ anomaly values ਦੀ length ਵੱਖਰੀ ਹੈ।")
    if len(y) < 30:
        raise ValueError("ਘੱਟੋ-ਘੱਟ 30 annual observations ਚਾਹੀਦੀਆਂ ਹਨ।")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Data ਵਿੱਚ NaN ਜਾਂ infinite values ਹਨ।")
    year_steps = np.diff(x)
    if np.any(year_steps <= 0):
        raise ValueError("Years strictly increasing ਅਤੇ unique ਹੋਣੇ ਚਾਹੀਦੇ ਹਨ।")
    if not np.allclose(year_steps, 1.0):
        raise ValueError(
            "Annual series ਵਿੱਚ ਇੱਕ ਜਾਂ ਵੱਧ ਸਾਲ missing ਹਨ। Regular annual time series ਲਈ "
            "gaps ਨੂੰ source data ਨਾਲ resolve ਕਰੋ; values ਨੂੰ ਚੁੱਪਚਾਪ interpolate ਨਹੀਂ ਕੀਤਾ ਗਿਆ।"
        )
    return x, y


def _lstm_predict_one_step(
    history: np.ndarray,
    window: int = 10,
    epochs: int = 40,
    seed: int = 42,
) -> float:
    """Fit an LSTM on past-only observations and predict the next year."""
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input, LSTM
    except ImportError as exc:
        raise ModelError(
            "TensorFlow ਇੰਸਟਾਲ ਨਹੀਂ। requirements.txt ਇੰਸਟਾਲ ਕਰੋ ਜਾਂ LSTM ਨੂੰ off ਰੱਖੋ।"
        ) from exc

    history = np.asarray(history, dtype=float).reshape(-1, 1)
    if len(history) <= window + 12:
        raise ModelError("LSTM ਲਈ ਇਸ fold ਵਿੱਚ training observations ਘੱਟ ਹਨ।")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(history).astype(np.float32)

    X, y = [], []
    for idx in range(window, len(scaled)):
        X.append(scaled[idx - window:idx, 0])
        y.append(scaled[idx, 0])

    X_arr = np.asarray(X, dtype=np.float32).reshape(-1, window, 1)
    y_arr = np.asarray(y, dtype=np.float32)

    model = Sequential(
        [
            Input(shape=(window, 1)),
            LSTM(8, activation="tanh"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mae")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            min_delta=1e-4,
        )
    ]
    validation_split = 0.15 if len(X_arr) >= 25 else 0.0
    fit_kwargs: dict[str, Any] = {
        "x": X_arr,
        "y": y_arr,
        "epochs": max(10, int(epochs)),
        "batch_size": min(8, max(2, len(X_arr) // 4)),
        "verbose": 0,
        "shuffle": False,
    }
    if validation_split:
        fit_kwargs["validation_split"] = validation_split
        fit_kwargs["callbacks"] = callbacks

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(**fit_kwargs)

    last_window = scaled[-window:].reshape(1, window, 1)
    pred_scaled = model.predict(last_window, verbose=0).reshape(-1, 1)
    prediction = float(scaler.inverse_transform(pred_scaled)[0, 0])
    del model
    tf.keras.backend.clear_session()
    return prediction


def _metrics(actual: list[float], predicted: list[float]) -> dict[str, float]:
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)
    if len(actual_arr) == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "Bias": float("nan")}
    return {
        "MAE": float(mean_absolute_error(actual_arr, pred_arr)),
        "RMSE": float(math.sqrt(mean_squared_error(actual_arr, pred_arr))),
        "Bias": float(np.mean(pred_arr - actual_arr)),
    }


def walk_forward_evaluate(
    annual: pd.DataFrame,
    test_years: int = 8,
    window: int = 10,
    include_lstm: bool = True,
    epochs: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window one-step-ahead walk-forward validation.

    Each test year is predicted using only earlier years. Linear regression and
    persistence are re-estimated per fold. LSTM is also re-fit per fold, which
    is slower but avoids training on future test observations.
    """
    years, values = _validate_series(annual["year"], annual["anomaly"])
    folds = min(max(3, int(test_years)), len(values) - max(30, window + 15))
    if folds < 3:
        raise ModelError("Walk-forward testing ਲਈ history ਬਹੁਤ ਛੋਟੀ ਹੈ।")
    start_idx = len(values) - folds

    records: list[dict[str, float | int]] = []
    for idx in range(start_idx, len(values)):
        train_years = years[:idx]
        train_values = values[:idx]
        actual = float(values[idx])
        target_year = int(years[idx])

        persistence_pred = float(train_values[-1])

        linear = LinearRegression()
        linear.fit(train_years.reshape(-1, 1), train_values)
        linear_pred = float(linear.predict(np.array([[years[idx]]]))[0])

        record: dict[str, float | int] = {
            "year": target_year,
            "actual": actual,
            "Persistence": persistence_pred,
            "Linear Trend": linear_pred,
        }

        if include_lstm:
            try:
                record["LSTM"] = _lstm_predict_one_step(
                    train_values,
                    window=window,
                    epochs=epochs,
                    seed=42 + idx,
                )
            except ModelError:
                raise
            except Exception as exc:
                raise ModelError(
                    f"LSTM {target_year} fold ਵਿੱਚ fail ਹੋਇਆ ({type(exc).__name__})."
                ) from exc

        records.append(record)

    predictions = pd.DataFrame(records)
    metric_rows = []
    for model_name in [c for c in predictions.columns if c not in {"year", "actual"}]:
        result = _metrics(
            predictions["actual"].tolist(),
            predictions[model_name].tolist(),
        )
        metric_rows.append({"Model": model_name, **result})

    metrics = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    return metrics, predictions


def forecast_persistence(values, horizon: int) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) == 0 or horizon < 1:
        raise ValueError("Invalid persistence forecast input.")
    return np.repeat(values[-1], horizon).astype(float)


def forecast_linear(years, values, horizon: int) -> np.ndarray:
    years_arr, values_arr = _validate_series(years, values)
    if horizon < 1 or horizon > 20:
        raise ValueError("Forecast horizon 1 ਤੋਂ 20 ਸਾਲ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।")
    model = LinearRegression()
    model.fit(years_arr.reshape(-1, 1), values_arr)
    future_years = np.arange(int(years_arr[-1]) + 1, int(years_arr[-1]) + 1 + horizon)
    return model.predict(future_years.reshape(-1, 1)).astype(float)


def forecast_lstm(
    values,
    horizon: int = 5,
    window: int = 10,
    epochs: int = 60,
) -> np.ndarray:
    """Recursive LSTM forecast. Output is an experimental anomaly estimate."""
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input, LSTM
    except ImportError as exc:
        raise ModelError("LSTM ਲਈ TensorFlow ਇੰਸਟਾਲ ਨਹੀਂ।") from exc

    values_arr = np.asarray(values, dtype=float).reshape(-1)
    if len(values_arr) < max(30, window + 15):
        raise ModelError("LSTM forecast ਲਈ ਇਤਿਹਾਸਕ ਡਾਟਾ ਘੱਟ ਹੈ।")
    if not 1 <= int(horizon) <= 10:
        raise ValueError("Forecast horizon 1 ਤੋਂ 10 ਸਾਲ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values_arr.reshape(-1, 1)).astype(np.float32)

    X, y = [], []
    for idx in range(window, len(scaled)):
        X.append(scaled[idx - window:idx, 0])
        y.append(scaled[idx, 0])
    X_arr = np.asarray(X, dtype=np.float32).reshape(-1, window, 1)
    y_arr = np.asarray(y, dtype=np.float32)

    model = Sequential(
        [Input(shape=(window, 1)), LSTM(8, activation="tanh"), Dense(1)]
    )
    model.compile(optimizer="adam", loss="mae")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    ]
    fit_kwargs: dict[str, Any] = {
        "x": X_arr,
        "y": y_arr,
        "epochs": max(10, int(epochs)),
        "batch_size": min(8, max(2, len(X_arr) // 4)),
        "verbose": 0,
        "shuffle": False,
    }
    if len(X_arr) >= 25:
        fit_kwargs.update(validation_split=0.15, callbacks=callbacks)
    model.fit(**fit_kwargs)

    state = scaled[-window:].reshape(1, window, 1)
    predictions: list[float] = []
    for _ in range(int(horizon)):
        next_scaled = model.predict(state, verbose=0).reshape(1, 1, 1)
        next_value = float(scaler.inverse_transform(next_scaled.reshape(-1, 1))[0, 0])
        predictions.append(next_value)
        state = np.concatenate([state[:, 1:, :], next_scaled], axis=1)

    del model
    tf.keras.backend.clear_session()
    return np.asarray(predictions, dtype=float)


def build_forecasts(
    annual: pd.DataFrame,
    horizon: int = 5,
    window: int = 10,
    epochs: int = 60,
    include_lstm: bool = True,
) -> pd.DataFrame:
    years, values = _validate_series(annual["year"], annual["anomaly"])
    future_years = np.arange(int(years[-1]) + 1, int(years[-1]) + horizon + 1)
    result = pd.DataFrame({"year": future_years})
    result["Persistence"] = forecast_persistence(values, horizon)
    result["Linear Trend"] = forecast_linear(years, values, horizon)
    if include_lstm:
        result["LSTM"] = forecast_lstm(
            values, horizon=horizon, window=window, epochs=epochs
        )
    return result


def add_illustrative_band(
    forecast: pd.DataFrame,
    model_name: str,
    validation_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Add a clearly non-probabilistic, widening residual-based guide band."""
    if model_name not in validation_predictions.columns:
        raise ValueError(f"Validation predictions ਵਿੱਚ {model_name} ਨਹੀਂ ਹੈ।")
    residuals = (
        validation_predictions["actual"].to_numpy(dtype=float)
        - validation_predictions[model_name].to_numpy(dtype=float)
    )
    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    out = forecast.copy()
    steps = np.arange(1, len(out) + 1, dtype=float)
    half_width = max(rmse, 0.03) * np.sqrt(steps)
    out["illustrative_lower"] = out[model_name].to_numpy(dtype=float) - half_width
    out["illustrative_upper"] = out[model_name].to_numpy(dtype=float) + half_width
    out["validation_rmse"] = rmse
    return out
