"""NASA GISTEMP v4 data loading and validation utilities."""
from __future__ import annotations

from io import StringIO
from typing import BinaryIO

import pandas as pd
import requests

NASA_GISTEMP_CSV_URL = (
    "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
)
NASA_SOURCE_NAME = "NASA GISS Surface Temperature Analysis (GISTEMP v4)"
MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


class DataValidationError(ValueError):
    """Raised when the supplied climate data cannot be safely interpreted."""


def _clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame


def _annual_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert either NASA's monthly table or a year/anomaly CSV to annual data.

    NASA's official GLB.Ts+dSST.csv has a title line followed by a header row.
    In that format, only years with all 12 monthly values are kept. This avoids
    accidentally treating a partial current year as a complete annual mean.
    """
    frame = _clean_columns(frame)
    lower_map = {str(col).strip().lower(): col for col in frame.columns}

    if "year" not in lower_map:
        raise DataValidationError(
            "CSV ਵਿੱਚ 'Year' ਕਾਲਮ ਨਹੀਂ ਮਿਲਿਆ। NASA GISTEMP CSV ਜਾਂ 'year,anomaly' CSV ਵਰਤੋ।"
        )

    year_col = lower_map["year"]
    years = pd.to_numeric(frame[year_col], errors="coerce")

    # Accept a compact annual CSV with explicit anomaly column.
    if "anomaly" in lower_map:
        anomaly_col = lower_map["anomaly"]
        anomalies = pd.to_numeric(frame[anomaly_col], errors="coerce")
        annual = pd.DataFrame({"year": years, "anomaly": anomalies})
        annual = annual.dropna(subset=["year", "anomaly"])
        annual["year"] = annual["year"].astype(int)
        annual = annual.sort_values("year")
        return _validate_annual(annual)

    # NASA's official global table contains Jan-Dec columns. Ignore J-D when
    # deriving the annual mean; require all twelve monthly values instead.
    month_map = {month.lower(): month for month in MONTHS}
    normalized = {str(col).strip().lower(): col for col in frame.columns}
    missing = [month for month in MONTHS if month.lower() not in normalized]
    if missing:
        raise DataValidationError(
            "CSV ਵਿੱਚ 'anomaly' ਕਾਲਮ ਨਹੀਂ ਅਤੇ NASA ਦੇ ਸਾਰੇ 12 month columns ਵੀ ਨਹੀਂ ਮਿਲੇ।"
        )

    monthly = pd.DataFrame(
        {
            month: pd.to_numeric(frame[normalized[month.lower()]], errors="coerce")
            for month in MONTHS
        }
    )
    monthly_count = monthly.notna().sum(axis=1)
    complete = monthly_count.eq(12) & years.notna()
    annual = pd.DataFrame(
        {
            "year": years.loc[complete].astype(int),
            "anomaly": monthly.loc[complete].mean(axis=1),
        }
    )
    annual = annual.sort_values("year")
    return _validate_annual(annual)


def _validate_annual(annual: pd.DataFrame) -> pd.DataFrame:
    annual = annual[["year", "anomaly"]].copy()
    annual["year"] = pd.to_numeric(annual["year"], errors="coerce")
    annual["anomaly"] = pd.to_numeric(annual["anomaly"], errors="coerce")
    annual = annual.dropna(subset=["year", "anomaly"])
    annual["year"] = annual["year"].astype(int)
    annual = annual.sort_values("year").reset_index(drop=True)

    if annual.empty:
        raise DataValidationError("ਕੋਈ valid annual temperature anomaly data ਨਹੀਂ ਮਿਲਿਆ।")
    if annual["year"].duplicated().any():
        duplicates = annual.loc[annual["year"].duplicated(), "year"].tolist()
        raise DataValidationError(f"Duplicate years ਮਿਲੇ: {duplicates[:5]}")
    if len(annual) < 30:
        raise DataValidationError(
            f"ਸਿਰਫ਼ {len(annual)} annual records ਮਿਲੇ। Research ਲਈ ਘੱਟੋ-ਘੱਟ 30 ਲੋੜੀਂਦੇ ਹਨ।"
        )
    if not annual["year"].between(1800, 2200).all():
        raise DataValidationError("Year values ਦੀ range ਗਲਤ ਲੱਗਦੀ ਹੈ।")
    if not annual["anomaly"].between(-5, 5).all():
        raise DataValidationError(
            "Anomaly values -5°C ਤੋਂ +5°C ਦੀ validation range ਤੋਂ ਬਾਹਰ ਹਨ। Units/columns ਚੈੱਕ ਕਰੋ।"
        )

    # Do not silently interpolate missing years: report them to the dashboard.
    return annual


def parse_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Parse a NASA-format CSV or a compact year/anomaly CSV upload."""
    try:
        raw = uploaded_file.getvalue()
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataValidationError("CSV UTF-8 format ਵਿੱਚ ਨਹੀਂ ਹੈ।") from exc

    # NASA's downloadable table has one descriptive title line before headers.
    # Try the title-line format first, then a regular CSV.
    errors: list[str] = []
    for skiprows in (1, 0):
        try:
            frame = pd.read_csv(
                StringIO(text),
                skiprows=skiprows,
                na_values=["***", "****", ""],
                keep_default_na=True,
            )
            return _annual_from_frame(frame)
        except Exception as exc:  # continue to the other known header layout
            errors.append(str(exc))

    raise DataValidationError(
        "CSV format ਪੜ੍ਹਿਆ ਨਹੀਂ ਜਾ ਸਕਿਆ। 'year,anomaly' ਜਾਂ NASA GISTEMP monthly CSV ਵਰਤੋ। "
        + " | ".join(errors[-2:])
    )


def fetch_nasa_gistemp(timeout: int = 30) -> pd.DataFrame:
    """Fetch the official NASA global monthly CSV and return complete annual means."""
    headers = {"User-Agent": "NASA-Climate-Research-Dashboard/1.0 (educational use)"}
    try:
        response = requests.get(
            NASA_GISTEMP_CSV_URL,
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataValidationError(
            f"NASA ਤੋਂ ਡਾਟਾ ਨਹੀਂ ਆ ਸਕਿਆ ({type(exc).__name__}). Internet ਜਾਂ local CSV upload ਚੈੱਕ ਕਰੋ।"
        ) from exc

    try:
        text = response.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataValidationError("NASA CSV ਦੀ encoding ਪੜ੍ਹੀ ਨਹੀਂ ਜਾ ਸਕੀ।") from exc

    frame = None
    errors: list[str] = []
    for skiprows in (1, 0):
        try:
            candidate = pd.read_csv(
                StringIO(text),
                skiprows=skiprows,
                na_values=["***", "****", ""],
                keep_default_na=True,
            )
            frame = _annual_from_frame(candidate)
            break
        except Exception as exc:
            errors.append(str(exc))

    if frame is None:
        raise DataValidationError(
            "NASA CSV ਦਾ format ਉਮੀਦ ਤੋਂ ਵੱਖਰਾ ਹੈ: " + " | ".join(errors[-2:])
        )
    return frame


def find_year_gaps(annual: pd.DataFrame) -> list[int]:
    years = annual["year"].astype(int).tolist()
    present = set(years)
    return [year for year in range(min(years), max(years) + 1) if year not in present]
