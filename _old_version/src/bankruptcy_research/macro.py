"""FRED macroeconomic data ingestion and annualization.

External macro features are the only non-firm-level enrichment used in the
research pipeline.  The dataset has anonymized firm identifiers, so joining SEC,
WRDS, CRSP, or Compustat firm-level data would be unreliable.  FRED series are
instead annualized and joined by fiscal feature year only.
"""

from __future__ import annotations

import os
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import FRED_SERIES


def fred_url(series_id: str) -> str:
    """Return the best available FRED URL for one series."""

    api_key = os.environ.get("FRED_API_KEY")
    if api_key:
        # Prefer the official observations endpoint when the user provides an
        # API key.  This path is easier to audit against FRED documentation.
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": "1985-01-01",
            "observation_end": "2025-12-31",
        }
        return "https://api.stlouisfed.org/fred/series/observations?" + urllib.parse.urlencode(params)

    # Public CSV fallback.  This keeps the pipeline runnable without requiring
    # secrets in a dissertation/reproduction environment.
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def fetch_fred_series(series_id: str, cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """Fetch or read a cached monthly/quarterly FRED series."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{series_id}.csv"
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path)

    url = fred_url(series_id)
    if "api.stlouisfed.org" in url:
        raw = pd.read_json(url)
        observations = pd.json_normalize(raw["observations"])
        data = observations[["date", "value"]].rename(columns={"date": "observation_date", "value": series_id})
    else:
        data = pd.read_csv(url)

    # FRED sometimes encodes missing observations as "." strings.
    data[series_id] = pd.to_numeric(data[series_id].replace(".", np.nan), errors="coerce")
    data.to_csv(cache_path, index=False)
    return data


def build_macro_features(cache_dir: Path, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build annual macro variables and a data dictionary."""

    frames = []
    for series_id in FRED_SERIES:
        series = fetch_fred_series(series_id, cache_dir, refresh)
        series["observation_date"] = pd.to_datetime(series["observation_date"])
        series["year"] = series["observation_date"].dt.year

        # Most series are summarized by annual mean.  For recession indicators,
        # the annual max is also needed to flag whether any month was in recession.
        annual = (
            series.groupby("year")[series_id]
            .agg(["mean", "max"])
            .rename(columns={"mean": series_id, "max": f"{series_id}_max"})
        )
        frames.append(annual)
    macro = pd.concat(frames, axis=1).sort_index()
    out = pd.DataFrame(index=macro.index)

    # Growth rates are annual percent changes.  Level variables are annual means.
    out["real_gdp"] = macro["GDPC1"]
    out["real_gdp_growth"] = macro["GDPC1"].pct_change() * 100
    out["unemployment_rate"] = macro["UNRATE"]
    out["cpi"] = macro["CPIAUCSL"]
    out["inflation_rate"] = macro["CPIAUCSL"].pct_change() * 100
    out["fed_funds_rate"] = macro["FEDFUNDS"]
    out["term_spread"] = macro["T10Y2Y"]
    out["aaa_yield"] = macro["AAA"]
    out["baa_yield"] = macro["BAA"]
    out["credit_spread"] = macro["BAA"] - macro["AAA"]
    out["recession_share"] = macro["USREC"]
    out["recession_flag"] = macro["USREC_max"]
    out["industrial_production"] = macro["INDPRO"]
    out["industrial_production_growth"] = macro["INDPRO"].pct_change() * 100

    # Keep a broad year range so feature engineering can safely cover train,
    # validation, test, and future sensitivity extensions.
    out = out.reset_index().rename(columns={"index": "year"})
    out = out[(out["year"] >= 1990) & (out["year"] <= 2025)].copy()

    # Fill boundary gaps caused by percent-change calculations or release
    # frequencies.  The run command later checks that 1999-2018 has no missing
    # annual join values.
    out = out.ffill().bfill()
    dictionary = pd.DataFrame(
        [
            {"series_id": sid, "description": desc, "source": "Federal Reserve Economic Data (FRED)"}
            for sid, desc in FRED_SERIES.items()
        ]
    )
    return out, dictionary
