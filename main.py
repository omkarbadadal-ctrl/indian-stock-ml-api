from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    import yfinance as yf
except ImportError:  # Allows health/model tests without the optional data provider installed.
    yf = None


# -----------------------------------------------------------------------------
# Paths, logging and trusted model loading
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
METADATA_PATH = Path(
    os.getenv(
        "MODEL_METADATA_PATH",
        str(BASE_DIR / "config" / "model_metadata.json"),
    )
)
EXPECTED_SHA_PATH = BASE_DIR / "config" / "model_sha256.txt"
HISTORICAL_START = "2015-01-01"
CACHE_TTL_SECONDS = int(os.getenv("DATA_CACHE_TTL_SECONDS", "21600"))  # 6 hours
IST = ZoneInfo("Asia/Kolkata")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("indian-stock-ml")

if not METADATA_PATH.is_file():
    raise RuntimeError(f"Model metadata not found at: {METADATA_PATH}")

with METADATA_PATH.open("r", encoding="utf-8") as f:
    METADATA: dict[str, Any] = json.load(f)

if not EXPECTED_SHA_PATH.is_file():
    raise RuntimeError(
        f"Expected model SHA-256 file is missing: {EXPECTED_SHA_PATH}"
    )

EXPECTED_MODEL_SHA256 = EXPECTED_SHA_PATH.read_text(encoding="utf-8").strip().lower()
if len(EXPECTED_MODEL_SHA256) != 64 or any(
    c not in "0123456789abcdef" for c in EXPECTED_MODEL_SHA256
):
    raise RuntimeError("config/model_sha256.txt does not contain a valid SHA-256 checksum.")


def _download_model_from_github_release(destination: Path) -> Path:
    """Download the project's pinned model asset from a private GitHub release.

    Required Render secret:
        GITHUB_TOKEN: fine-grained token with Contents: Read-only access

    Optional environment variables:
        GITHUB_REPOSITORY: owner/repository
        GITHUB_RELEASE_TAG: release tag (default: model-v1.0)
        GITHUB_MODEL_ASSET: release asset filename (default: model_bundle.joblib)

    The downloaded artifact is checked against config/model_sha256.txt before
    joblib is allowed to load it.
    """
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if not github_token:
        raise RuntimeError(
            "GITHUB_TOKEN is not configured. Add it as a secret environment "
            "variable in Render; never put it in source code."
        )

    repository = os.getenv(
        "GITHUB_REPOSITORY",
        "omkarbadadal-ctrl/indian-stock-ml-api",
    ).strip()
    release_tag = os.getenv("GITHUB_RELEASE_TAG", "model-v1.0").strip()
    asset_name = os.getenv("GITHUB_MODEL_ASSET", "model_bundle.joblib").strip()

    if "/" not in repository or not all((release_tag, asset_name)):
        raise RuntimeError(
            "Invalid GitHub release configuration. Check GITHUB_REPOSITORY, "
            "GITHUB_RELEASE_TAG and GITHUB_MODEL_ASSET."
        )

    api_headers = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    release_url = (
        f"https://api.github.com/repos/{repository}/releases/tags/{release_tag}"
    )

    logger.info(
        "Looking up model asset '%s' in GitHub release '%s'.",
        asset_name,
        release_tag,
    )

    try:
        release_response = requests.get(
            release_url,
            headers=api_headers,
            timeout=(15, 45),
        )
        release_response.raise_for_status()
        release_data = release_response.json()
    except requests.RequestException as exc:
        detail = "GitHub release lookup failed. Check the token, repository access, release tag and Render outbound connectivity."
        raise RuntimeError(detail) from exc
    except ValueError as exc:
        raise RuntimeError("GitHub returned invalid release metadata.") from exc

    if release_data.get("draft"):
        raise RuntimeError("The configured GitHub release is still a draft.")

    assets = release_data.get("assets", [])
    asset = next(
        (
            item
            for item in assets
            if item.get("name") == asset_name and item.get("state") == "uploaded"
        ),
        None,
    )
    if asset is None:
        available = [item.get("name", "<unnamed>") for item in assets]
        raise RuntimeError(
            f"Asset '{asset_name}' was not found in release '{release_tag}'. "
            f"Available assets: {available}"
        )

    asset_size = int(asset.get("size", 0))
    max_asset_bytes = 250 * 1024 * 1024
    if asset_size <= 0 or asset_size > max_asset_bytes:
        raise RuntimeError(
            f"Unexpected model asset size ({asset_size} bytes); refusing download."
        )

    asset_api_url = asset.get("url")
    if not asset_api_url:
        raise RuntimeError("GitHub release asset metadata has no API URL.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".part")
    download_headers = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/octet-stream",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    logger.info(
        "Downloading model asset (%.2f MB) from GitHub Releases.",
        asset_size / (1024 * 1024),
    )

    digest = hashlib.sha256()
    downloaded_size = 0

    try:
        # GitHub may respond with a redirect to a short-lived release-assets URL.
        # requests follows that redirect; the GitHub token is not needed by the
        # signed asset host.
        with requests.get(
            asset_api_url,
            headers=download_headers,
            stream=True,
            allow_redirects=True,
            timeout=(30, 300),
        ) as download_response:
            download_response.raise_for_status()

            with temporary_path.open("wb") as output:
                for chunk in download_response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if not chunk:
                        continue
                    downloaded_size += len(chunk)
                    if downloaded_size > max_asset_bytes:
                        raise RuntimeError("Downloaded model exceeds the configured size limit.")
                    output.write(chunk)
                    digest.update(chunk)

        if downloaded_size != asset_size:
            raise RuntimeError(
                f"Downloaded model size mismatch: GitHub reported {asset_size} bytes, "
                f"received {downloaded_size} bytes."
            )

        actual_sha256 = digest.hexdigest()
        if actual_sha256 != EXPECTED_MODEL_SHA256:
            raise RuntimeError(
                "Downloaded model SHA-256 does not match config/model_sha256.txt. "
                "The artifact will not be loaded."
            )

        # If GitHub provides an asset digest, verify that as an additional check.
        github_digest = asset.get("digest")
        if github_digest and github_digest.lower() != f"sha256:{actual_sha256}":
            raise RuntimeError("GitHub release asset digest verification failed.")

        temporary_path.replace(destination)
        logger.info("Model download and SHA-256 verification succeeded.")
        return destination

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


# Prefer a model already present locally. On Render, the model is intentionally
# not committed to the repository; it is fetched from the private GitHub release.
configured_model_path = os.getenv("MODEL_BUNDLE_PATH", "").strip()
if configured_model_path:
    MODEL_PATH = Path(configured_model_path)
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"MODEL_BUNDLE_PATH was explicitly configured but does not exist: {MODEL_PATH}"
        )
elif (MODEL_DIR / "model_bundle.joblib").is_file():
    MODEL_PATH = MODEL_DIR / "model_bundle.joblib"
else:
    MODEL_PATH = Path(
        os.getenv(
            "MODEL_DOWNLOAD_PATH",
            "/tmp/indian_stock_ml_model_bundle.joblib",
        )
    )
    _download_model_from_github_release(MODEL_PATH)

if not MODEL_PATH.is_file():
    raise RuntimeError(f"Trusted model bundle not found at: {MODEL_PATH}")

MODEL_BUNDLE_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
if MODEL_BUNDLE_SHA256 != EXPECTED_MODEL_SHA256:
    raise RuntimeError(
        "Model bundle SHA-256 check failed; refusing to load this artifact."
    )

# joblib/pickle artifacts can execute code when loaded. Only load this trusted,
# checksum-verified artifact; never accept arbitrary user-uploaded model files.
MODEL_BUNDLE: dict[str, Any] = joblib.load(MODEL_PATH)
MODELS: dict[str, dict[int, Any]] = MODEL_BUNDLE["models"]
INDUSTRY_MAP: dict[str, str] = {
    str(k): str(v) for k, v in METADATA["industry_map"].items()
}
INDEX_TICKERS: dict[str, str] = {
    str(k): str(v) for k, v in METADATA["index_tickers"].items()
}
BASE_FEATURES: list[str] = [str(x) for x in METADATA["base_features"]]
HORIZONS: list[int] = [int(x) for x in METADATA["horizons"]]
CLASS_LABELS = {0: "STOP", 1: "TIME", 2: "TARGET"}
SELECTED_THRESHOLDS: dict[str, Any] = METADATA.get("selected_validation_thresholds", {})

# Validate all six saved model schemas at startup. Do not infer or change order.
FEATURE_COLUMNS: dict[int, dict[str, list[str]]] = {}
for h in HORIZONS:
    FEATURE_COLUMNS[h] = {}
    for algo in ("random_forest", "xgboost"):
        model = MODELS[algo][h]
        bundle_cols = [str(c) for c in METADATA["feature_columns_by_horizon"][str(h)][algo]]
        estimator_cols = [str(c) for c in getattr(model, "feature_names_in_", [])]
        if not estimator_cols:
            raise RuntimeError(f"Model {algo}/{h}D has no feature_names_in_ schema.")
        if bundle_cols != estimator_cols:
            raise RuntimeError(f"Feature schema mismatch for {algo}/{h}D.")
        if list(getattr(model, "classes_", [])) != [0, 1, 2]:
            raise RuntimeError(f"Unexpected class order for {algo}/{h}D.")
        FEATURE_COLUMNS[h][algo] = bundle_cols


# -----------------------------------------------------------------------------
# Company display names. The saved metadata does not contain legal company names;
# this dictionary supplies familiar UI labels for the current saved universe.
# Unknown names safely fall back to the NSE symbol.
# -----------------------------------------------------------------------------

COMPANY_NAMES = {
    "ADANIENT.NS": "Adani Enterprises",
    "ADANIPORTS.NS": "Adani Ports and SEZ",
    "APOLLOHOSP.NS": "Apollo Hospitals",
    "ASIANPAINT.NS": "Asian Paints",
    "AXISBANK.NS": "Axis Bank",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "BAJAJFINSV.NS": "Bajaj Finserv",
    "BAJFINANCE.NS": "Bajaj Finance",
    "BEL.NS": "Bharat Electronics",
    "BHARTIARTL.NS": "Bharti Airtel",
    "BSE.NS": "BSE Limited",
    "CIPLA.NS": "Cipla",
    "COALINDIA.NS": "Coal India",
    "DRREDDY.NS": "Dr. Reddy's Laboratories",
    "EICHERMOT.NS": "Eicher Motors",
    "ETERNAL.NS": "Eternal Limited",
    "GRASIM.NS": "Grasim Industries",
    "HCLTECH.NS": "HCL Technologies",
    "HDFCBANK.NS": "HDFC Bank",
    "HDFCLIFE.NS": "HDFC Life Insurance",
    "HINDALCO.NS": "Hindalco Industries",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ICICIBANK.NS": "ICICI Bank",
    "INDIGO.NS": "InterGlobe Aviation",
    "INFY.NS": "Infosys",
    "ITC.NS": "ITC Limited",
    "JIOFIN.NS": "Jio Financial Services",
    "JSWSTEEL.NS": "JSW Steel",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "LT.NS": "Larsen & Toubro",
    "M&M.NS": "Mahindra & Mahindra",
    "MARUTI.NS": "Maruti Suzuki India",
    "MAXHEALTH.NS": "Max Healthcare",
    "NESTLEIND.NS": "Nestle India",
    "NTPC.NS": "NTPC Limited",
    "ONGC.NS": "Oil & Natural Gas Corporation",
    "POWERGRID.NS": "Power Grid Corporation",
    "RELIANCE.NS": "Reliance Industries",
    "SBILIFE.NS": "SBI Life Insurance",
    "SBIN.NS": "State Bank of India",
    "SHRIRAMFIN.NS": "Shriram Finance",
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries",
    "TATACONSUM.NS": "Tata Consumer Products",
    "TATASTEEL.NS": "Tata Steel",
    "TCS.NS": "Tata Consultancy Services",
    "TECHM.NS": "Tech Mahindra",
    "TITAN.NS": "Titan Company",
    "TMPV.NS": "Tata Motors Passenger Vehicles",
    "TRENT.NS": "Trent Limited",
    "ULTRACEMCO.NS": "UltraTech Cement",
}


# -----------------------------------------------------------------------------
# FastAPI and CORS
# -----------------------------------------------------------------------------

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5500,http://127.0.0.1:5500"
)
ALLOWED_ORIGINS = [x.strip() for x in raw_origins.split(",") if x.strip()]

app = FastAPI(
    title="Indian Stock ML Research API",
    description=(
        "Research-only inference API for the supplied Random Forest and "
        "XGBoost Triple Barrier models. Scores are uncalibrated model scores, "
        "not guaranteed probabilities or investment advice."
    ),
    version=str(METADATA.get("model_version", "1.0-research")),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


# -----------------------------------------------------------------------------
# Request schema
# -----------------------------------------------------------------------------

class PredictRequest(BaseModel):
    ticker: str = Field(..., min_length=3, max_length=30)
    algorithm: Literal["random_forest", "xgboost"] = "xgboost"
    horizon: Literal[5, 10, 20] = 5
    planned_entry_price: float | None = Field(default=None, gt=0)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


# -----------------------------------------------------------------------------
# In-memory data cache. Market/index data is shared by all stock requests.
# -----------------------------------------------------------------------------

_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.RLock()


def _cache_get_or_build(key: str, builder):
    now = time.time()
    with _cache_lock:
        cached = _cache.get(key)
        if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
            value = cached[1]
            return value.copy() if isinstance(value, pd.DataFrame) else value

    value = builder()

    with _cache_lock:
        _cache[key] = (time.time(), value)

    return value.copy() if isinstance(value, pd.DataFrame) else value


def _today_plus_one_ist() -> str:
    return (datetime.now(IST).date() + timedelta(days=1)).isoformat()


def _normalize_yfinance_history(history: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the notebook's Date normalization for yfinance daily bars."""
    if history is None or history.empty:
        return pd.DataFrame()

    df = history.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]) for c in df.columns]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.reset_index()

    date_col = next(
        (c for c in df.columns if str(c).lower() in ("date", "datetime")),
        None,
    )
    if date_col is None:
        raise ValueError("Yahoo Finance response has no Date column.")

    dates = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df["Date"] = (
        dates.dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    df = df.dropna(subset=["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def _fetch_history_uncached(ticker: str) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is not installed in this backend runtime.")

    try:
        hist = yf.Ticker(ticker).history(
            start=HISTORICAL_START,
            end=_today_plus_one_ist(),
            interval="1d",
            auto_adjust=True,
            actions=True,
            repair=False,
            timeout=30,
        )
    except Exception as exc:
        logger.exception("Yahoo Finance download failed for %s", ticker)
        raise RuntimeError(f"Historical data download failed for {ticker}: {exc}") from exc

    normalized = _normalize_yfinance_history(hist)
    if normalized.empty:
        raise RuntimeError(f"No daily historical data returned for {ticker}.")
    return normalized


def _get_history(ticker: str) -> pd.DataFrame:
    return _cache_get_or_build(
        f"history::{ticker}",
        lambda: _fetch_history_uncached(ticker),
    )


def _clean_stock_history(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{ticker} data is missing required columns: {missing}")

    out = df.copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.drop_duplicates(subset=["Date"], keep="last")
    invalid = (
        out[required].isna().any(axis=1)
        | (out[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (out["Volume"] <= 0)
        | (out["High"] < out["Low"])
        | (out["High"] < out[["Open", "Close"]].max(axis=1))
        | (out["Low"] > out[["Open", "Close"]].min(axis=1))
    )
    out = out.loc[~invalid].sort_values("Date").reset_index(drop=True)
    if len(out) < 220:
        raise RuntimeError(f"Not enough valid history for {ticker} to calculate the 200-day features.")
    return out


# -----------------------------------------------------------------------------
# Feature engineering copied from notebook Phase 7 formulas.
# Do not change indicator formulas without retraining/re-validating the models.
# -----------------------------------------------------------------------------

def _engineer_stock_features(stock_df: pd.DataFrame) -> pd.DataFrame:
    df = stock_df.copy().sort_values("Date").reset_index(drop=True)

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_price = df["Open"].astype(float)
    volume = df["Volume"].astype(float)

    df["Daily_Return"] = close.pct_change(fill_method=None)
    df["Return_5D"] = close.pct_change(5, fill_method=None)
    df["Return_10D"] = close.pct_change(10, fill_method=None)
    df["Return_20D"] = close.pct_change(20, fill_method=None)

    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))
    df["RSI_14"] = df["RSI_14"].mask((avg_loss == 0) & (avg_gain > 0), 100)
    df["RSI_14"] = df["RSI_14"].mask((avg_loss == 0) & (avg_gain == 0), 50)

    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    bb_middle = close.rolling(20).mean()
    rolling_std = close.rolling(20).std(ddof=0)
    bb_upper = bb_middle + 2 * rolling_std
    bb_lower = bb_middle - 2 * rolling_std
    df["BB_Width"] = (bb_upper - bb_lower) / bb_middle

    volume_ma20 = volume.rolling(20).mean()
    df["Volume_Ratio"] = volume / volume_ma20

    df["Price_vs_SMA20"] = close / df["SMA_20"] - 1
    df["Price_vs_SMA50"] = close / df["SMA_50"] - 1
    df["Price_vs_SMA200"] = close / df["SMA_200"] - 1
    df["SMA20_vs_SMA50"] = df["SMA_20"] / df["SMA_50"] - 1
    df["SMA50_vs_SMA200"] = df["SMA_50"] / df["SMA_200"] - 1

    df["MACD_Pct"] = df["MACD"] / close
    df["MACD_Signal_Pct"] = df["MACD_Signal"] / close
    df["MACD_Histogram_Pct"] = df["MACD_Histogram"] / close
    df["ATR_Pct"] = atr / close

    df["Volatility_20D"] = (
        df["Daily_Return"].rolling(20, min_periods=20).std() * np.sqrt(252)
    )

    df["High_Low_Pct"] = (high - low) / close
    df["Close_Open_Pct"] = (close - open_price) / open_price

    return df.replace([np.inf, -np.inf], np.nan)


def _engineer_index_features(index_df: pd.DataFrame, index_name: str) -> pd.DataFrame:
    if "Close" not in index_df.columns:
        raise RuntimeError(f"Index {index_name} has no Close prices.")

    df = index_df[["Date", "Close"]].copy().sort_values("Date")
    close = pd.to_numeric(df["Close"], errors="coerce")

    df[f"{index_name}_Return_1D"] = close.pct_change(1, fill_method=None)
    df[f"{index_name}_Return_5D"] = close.pct_change(5, fill_method=None)
    df[f"{index_name}_Return_20D"] = close.pct_change(20, fill_method=None)

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    df[f"{index_name}_Trend_20_50"] = sma20 / sma50 - 1

    df[f"{index_name}_Volatility_20D"] = (
        df[f"{index_name}_Return_1D"].rolling(20).std() * np.sqrt(252)
    )

    cols = [
        "Date",
        f"{index_name}_Return_1D",
        f"{index_name}_Return_5D",
        f"{index_name}_Return_20D",
        f"{index_name}_Trend_20_50",
        f"{index_name}_Volatility_20D",
    ]
    return df[cols].replace([np.inf, -np.inf], np.nan)


def _get_index_feature_frame(index_name: str, ticker: str) -> pd.DataFrame:
    def build():
        raw = _get_history(ticker)
        if "Close" not in raw.columns:
            raise RuntimeError(f"Index data {index_name} ({ticker}) has no Close column.")
        raw = raw.copy()
        raw["Close"] = pd.to_numeric(raw["Close"], errors="coerce")
        raw = raw.dropna(subset=["Date", "Close"])
        raw = raw[raw["Close"] > 0]
        if len(raw) < 60:
            raise RuntimeError(f"Insufficient index history for {index_name}.")
        return _engineer_index_features(raw, index_name)

    return _cache_get_or_build(f"index_features::{index_name}", build)


def _build_latest_features(ticker: str) -> tuple[pd.Series, pd.DataFrame]:
    stock_raw = _get_history(ticker)
    stock_clean = _clean_stock_history(stock_raw, ticker)
    stock_features = _engineer_stock_features(stock_clean)

    merged = stock_features.copy()
    for index_name, index_ticker in INDEX_TICKERS.items():
        index_features = _get_index_feature_frame(index_name, index_ticker)
        merged = merged.merge(
            index_features,
            on="Date",
            how="left",
            validate="many_to_one",
        )

    if "NIFTY50_Return_5D" not in merged.columns or "NIFTY50_Return_20D" not in merged.columns:
        raise RuntimeError("NIFTY50 market context is missing.")

    merged["Relative_NIFTY50_5D"] = (
        merged["Return_5D"] - merged["NIFTY50_Return_5D"]
    )
    merged["Relative_NIFTY50_20D"] = (
        merged["Return_20D"] - merged["NIFTY50_Return_20D"]
    )

    missing_base = [c for c in BASE_FEATURES if c not in merged.columns]
    if missing_base:
        raise RuntimeError(f"Feature calculation did not create required fields: {missing_base}")

    # Choose the newest date with all 66 required values available.
    # No forward-fill, zero-fill or invented values are used.
    values = merged[BASE_FEATURES].to_numpy(dtype=float)
    complete_mask = np.isfinite(values).all(axis=1)
    complete = merged.loc[complete_mask].sort_values("Date")

    if complete.empty:
        raise RuntimeError(
            "No date has all 66 model features. Check Yahoo Finance sector-index data."
        )

    latest = complete.iloc[-1].copy()
    return latest, merged


def get_latest_feature_row(ticker: str) -> tuple[pd.Series, pd.DataFrame]:
    return _cache_get_or_build(
        f"feature_row::{ticker}",
        lambda: _build_latest_features(ticker),
    )


# -----------------------------------------------------------------------------
# Feature alignment with exact training columns
# -----------------------------------------------------------------------------

def build_model_input(feature_row: pd.Series, ticker: str, algorithm: str, horizon: int) -> pd.DataFrame:
    industry = INDUSTRY_MAP.get(ticker)
    if not industry:
        raise ValueError(f"No saved industry mapping exists for {ticker}.")

    columns = FEATURE_COLUMNS[horizon][algorithm]
    values: dict[str, float] = {}

    for col in columns:
        if col in BASE_FEATURES:
            raw_value = feature_row.get(col, np.nan)
            values[col] = float(raw_value) if pd.notna(raw_value) else np.nan
        elif col.startswith("Industry_"):
            values[col] = 1.0 if col == f"Industry_{industry}" else 0.0
        else:
            raise ValueError(f"Unrecognized model input column: {col}")

    matrix = pd.DataFrame([[values[c] for c in columns]], columns=columns, dtype=float)

    if matrix.shape[1] != len(columns):
        raise ValueError("Model feature count mismatch.")
    if list(matrix.columns) != columns:
        raise ValueError("Model feature order mismatch.")
    if not np.isfinite(matrix.to_numpy()).all():
        missing = matrix.columns[~np.isfinite(matrix.iloc[0].to_numpy())].tolist()
        raise ValueError(f"Required model features are unavailable: {missing}")

    return matrix


# -----------------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": all(
            len(MODELS[a]) == 3 for a in ("random_forest", "xgboost")
        ),
        "model_version": METADATA.get("model_version", "unknown"),
        "market_data_provider": "Yahoo Finance via yfinance",
        "market_data_frequency": "daily",
        "model_bundle_sha256": MODEL_BUNDLE_SHA256,
        "research_only": True,
    }


@app.get("/stocks")
def list_stocks():
    stocks = []
    for ticker, industry in sorted(INDUSTRY_MAP.items()):
        symbol = ticker.removesuffix(".NS")
        stocks.append({
            "ticker": ticker,
            "symbol": symbol,
            "company_name": COMPANY_NAMES.get(ticker, symbol),
            "industry": industry,
        })
    return {"count": len(stocks), "stocks": stocks}


@app.get("/model-info")
def model_info():
    models = []
    for algo, label in (("random_forest", "Random Forest"), ("xgboost", "XGBoost")):
        for horizon in HORIZONS:
            models.append({
                "algorithm": algo,
                "label": label,
                "horizon_days": horizon,
                "input_columns": len(FEATURE_COLUMNS[horizon][algo]),
                "base_market_features": len(BASE_FEATURES),
                "industry_indicators": len(FEATURE_COLUMNS[horizon][algo]) - len(BASE_FEATURES),
            })

    return {
        "project_name": METADATA.get("project_name"),
        "model_version": METADATA.get("model_version"),
        "exported_at_utc": METADATA.get("exported_at_utc"),
        "prediction_horizons": HORIZONS,
        "base_feature_count": len(BASE_FEATURES),
        "models": models,
        "class_mapping": {"0": "STOP", "1": "TIME EXPIRY", "2": "TARGET"},
        "warnings": METADATA.get("warnings", []),
        "research_only": True,
        "scores_are_calibrated_probabilities": False,
    }


@app.get("/history")
def history(
    ticker: str = Query(..., min_length=3, max_length=30),
    limit: int = Query(180, ge=30, le=500),
):
    ticker = ticker.strip().upper()
    if ticker not in INDUSTRY_MAP:
        raise HTTPException(status_code=404, detail="Ticker is not in the saved NSE stock universe.")

    try:
        stock = _clean_stock_history(_get_history(ticker), ticker)
        stock = _engineer_stock_features(stock)
        stock = stock.tail(limit).copy()
        stock = stock.replace([np.inf, -np.inf], np.nan)

        bars = []
        for _, row in stock.iterrows():
            if pd.isna(row.get("Close")):
                continue
            bars.append({
                "date": pd.Timestamp(row["Date"]).date().isoformat(),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]),
                "sma20": float(row["SMA_20"]) if pd.notna(row.get("SMA_20")) else None,
                "sma50": float(row["SMA_50"]) if pd.notna(row.get("SMA_50")) else None,
            })

        return {
            "ticker": ticker,
            "company_name": COMPANY_NAMES.get(ticker, ticker.removesuffix(".NS")),
            "price_basis": "yfinance auto_adjust=True; adjusted daily OHLC",
            "bars": bars,
            "count": len(bars),
            "last_available_date": bars[-1]["date"] if bars else None,
        }
    except Exception as exc:
        logger.exception("History endpoint failed for %s", ticker)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/predict")
def predict(request: PredictRequest):
    ticker = request.ticker
    algorithm = request.algorithm
    horizon = int(request.horizon)

    if ticker not in INDUSTRY_MAP:
        raise HTTPException(status_code=404, detail="Ticker is not in the saved NSE stock universe.")

    try:
        feature_row, _ = get_latest_feature_row(ticker)
        matrix = build_model_input(feature_row, ticker, algorithm, horizon)

        model = MODELS[algorithm][horizon]
        probabilities = model.predict_proba(matrix)[0]
        classes = [int(c) for c in model.classes_]
        score_by_class = {cls: float(score) for cls, score in zip(classes, probabilities)}

        for class_id in (0, 1, 2):
            if class_id not in score_by_class:
                raise RuntimeError(f"Model output is missing class {class_id}.")

        predicted_class = max(score_by_class, key=score_by_class.get)
        target_score = score_by_class[2]
        threshold_key = f"{horizon}D_{algorithm}"
        threshold = SELECTED_THRESHOLDS.get(threshold_key)
        threshold = float(threshold) if threshold is not None else None

        watchlist_candidate = (
            threshold is not None and target_score >= threshold
        )
        watchlist_status = "WATCHLIST_CANDIDATE" if watchlist_candidate else "NO_TRADE"

        reference_close = float(feature_row["Close"])
        atr_pct = float(feature_row["ATR_Pct"])
        planned_entry = (
            float(request.planned_entry_price)
            if request.planned_entry_price is not None
            else reference_close
        )

        if not np.isfinite(atr_pct) or atr_pct <= 0 or atr_pct >= 1:
            raise ValueError("ATR percentage is invalid; refusing to calculate planning levels.")

        indicative_target = planned_entry * (1 + 2 * atr_pct)
        indicative_stop = planned_entry * (1 - atr_pct)
        downside_per_share = planned_entry - indicative_stop
        upside_per_share = indicative_target - planned_entry
        risk_reward = (
            upside_per_share / downside_per_share
            if downside_per_share > 0 else None
        )

        return {
            "ticker": ticker,
            "company_name": COMPANY_NAMES.get(ticker, ticker.removesuffix(".NS")),
            "last_available_trading_date": pd.Timestamp(feature_row["Date"]).date().isoformat(),
            "adjusted_reference_close": reference_close,
            "price_basis": "yfinance auto_adjust=True; adjusted historical OHLC, not an executable quote",
            "algorithm": algorithm,
            "algorithm_label": "Random Forest" if algorithm == "random_forest" else "XGBoost",
            "horizon_days": horizon,
            "predicted_class": predicted_class,
            "predicted_outcome": CLASS_LABELS[predicted_class],
            "model_scores": {
                "stop": score_by_class[0],
                "time_expiry": score_by_class[1],
                "target": score_by_class[2],
            },
            "score_type": "raw_un_calibrated_model_score",
            "validation_target_score_threshold": threshold,
            "watchlist_status": watchlist_status,
            "atr_pct": atr_pct,
            "trade_plan": {
                "planned_entry_price": planned_entry,
                "entry_source": "user_planned_entry" if request.planned_entry_price is not None else "adjusted_reference_close_illustration",
                "indicative_target_price": indicative_target,
                "indicative_stop_loss_price": indicative_stop,
                "risk_reward_ratio": risk_reward,
                "profit_target_atr_multiplier": 2.0,
                "stop_loss_atr_multiplier": 1.0,
                "note": "ATR-derived planning levels only. Not model-predicted guaranteed prices, executable quotes, or investment advice.",
            },
            "input_feature_count": len(BASE_FEATURES),
            "model_input_column_count": len(FEATURE_COLUMNS[horizon][algorithm]),
            "data_refresh_note": "Latest available daily Yahoo Finance data; it may be delayed or unavailable during provider outages.",
            "research_only": True,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for %s", ticker)
        raise HTTPException(status_code=502, detail=f"Prediction unavailable: {exc}") from exc
