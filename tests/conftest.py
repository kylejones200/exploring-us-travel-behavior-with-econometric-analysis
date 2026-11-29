"""Synthetic BTS-layout fixtures with known coefficients (offline, seeded)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from travel_behavior.config import RAW_DATE, RAW_GAS, RAW_GDP, RAW_MILES, RAW_UNEMPLOYMENT

SEED = 7
TRUE_GAS_ELASTICITY = -0.15
TRUE_UNEMPLOYMENT_EFFECT = -0.025  # log miles per percentage point
BASE_LOG_MILES = 26.3
NOISE_SD = 0.002
ARTICLE_DATE_FORMAT = "%Y %b %d %I:%M:%S %p"  # layout of the article's 2025 download
CURRENT_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"  # layout of the current BTS download


def build_synthetic_frame(seed: int = SEED) -> pd.DataFrame:
    """Monthly 2017-2025 series where log miles follows a known linear model."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-01-01", "2025-12-01", freq="MS")
    n = len(dates)
    gas = rng.uniform(2.0, 4.5, n)
    unemployment = rng.uniform(3.5, 9.0, n)
    month_effect = 0.05 * np.sin(2 * np.pi * (dates.month - 1) / 12)
    log_miles = (
        BASE_LOG_MILES
        + TRUE_GAS_ELASTICITY * np.log(gas)
        + TRUE_UNEMPLOYMENT_EFFECT * unemployment
        + month_effect
        + rng.normal(0, NOISE_SD, n)
    )
    gdp = np.where(dates.month % 3 == 1, 2e13 * (1 + 0.005 * np.arange(n) / 3), np.nan)
    return pd.DataFrame(
        {
            "date": dates,
            "miles": np.exp(log_miles),
            "gas": gas,
            "unemployment": unemployment,
            "gdp": gdp,
        }
    )


def write_bts_csv(frame: pd.DataFrame, path: Path, date_format: str, percent_strings: bool) -> Path:
    """Write ``frame`` in the BTS column layout.

    Args:
        frame: Output of :func:`build_synthetic_frame`.
        path: Destination CSV.
        date_format: Layout of the Date column.
        percent_strings: Write unemployment as ``"4.0%"`` (article download) instead of a
            fraction (current download), and prices with a dollar sign.
    """
    if percent_strings:
        unemployment = [f"{u:.1f}%" for u in frame["unemployment"]]
        gas = [f"${g:.3f}" for g in frame["gas"]]
    else:
        unemployment = frame["unemployment"] / 100
        gas = frame["gas"]
    out = pd.DataFrame(
        {
            "Index": range(len(frame)),
            RAW_DATE: frame["date"].dt.strftime(date_format),
            RAW_MILES: frame["miles"],
            RAW_GAS: gas,
            RAW_UNEMPLOYMENT: unemployment,
            RAW_GDP: frame["gdp"],
            "Unrelated Column": 1.0,
        }
    )
    out.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return build_synthetic_frame()


@pytest.fixture
def current_layout_csv(synthetic_frame, tmp_path) -> Path:
    return write_bts_csv(synthetic_frame, tmp_path / "current.csv", CURRENT_DATE_FORMAT, False)


@pytest.fixture
def article_layout_csv(synthetic_frame, tmp_path) -> Path:
    # GDP is given for every month here, so results do not depend on the forward fill.
    monthly_gdp = synthetic_frame.assign(gdp=synthetic_frame["gdp"].ffill())
    return write_bts_csv(monthly_gdp, tmp_path / "article.csv", ARTICLE_DATE_FORMAT, True)
