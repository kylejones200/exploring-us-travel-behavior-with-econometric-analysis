"""Load, clean and fetch the BTS Monthly Transportation Statistics file.

The bundled file is a 2026-11-29 download of the public BTS dataset (U.S. Government work,
public domain). :func:`fetch_bts_data` downloads a fresh copy.
"""

import hashlib
import logging
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from travel_behavior.config import (
    BTS_CSV_URL,
    COVID,
    DATA_FILE_SHA256,
    DATE,
    DATE_FORMATS,
    GAS,
    GDP,
    LOG_GAS,
    LOG_GDP,
    LOG_MILES,
    MILES,
    MONTH,
    MONTHS_FROM_ONSET,
    MONTHS_PER_YEAR,
    PERCENT_PER_FRACTION,
    RAW_TO_SHORT,
    SPLINE1,
    SPLINE1_SQ,
    SPLINE2,
    SPLINE2_SQ,
    UNEMPLOYMENT,
)

FRACTION_CEILING = 1.0  # an unemployment column whose values never exceed 1 is a fraction
DOWNLOAD_TIMEOUT_SECONDS = 60

logger = logging.getLogger(__name__)


def clean_numeric(series: pd.Series) -> pd.Series:
    """Remove currency symbols, thousands separators and percent signs, then convert.

    Args:
        series: Raw column as read from the CSV.

    Returns:
        Float series; unparseable entries become NaN.
    """
    text = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
    )
    return pd.to_numeric(text, errors="coerce")


def parse_bts_dates(series: pd.Series) -> pd.Series:
    """Parse the BTS date column, accepting each layout BTS has published.

    Args:
        series: Raw date strings such as ``"2018 Jan 01 12:00:00 AM"`` or
            ``"01/01/2018 12:00:00 AM"``.

    Returns:
        Datetime series; strings matching no known layout become NaT.
    """
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for date_format in DATE_FORMATS:
        missing = parsed.isna()
        parsed[missing] = pd.to_datetime(series[missing], format=date_format, errors="coerce")
    return parsed


def convert_unemployment_to_percent(rate: pd.Series) -> pd.Series:
    """Express the unemployment rate in percent.

    Older BTS downloads stored ``"4.0%"``; the current file stores ``0.04``. The article's
    coefficient (-0.025 per percentage point) needs percent.

    Args:
        rate: Unemployment rate after :func:`clean_numeric`.

    Returns:
        The rate in percent.
    """
    if rate.max() <= FRACTION_CEILING:
        return rate * PERCENT_PER_FRACTION
    return rate


def load_data(path: Path | str, start_month: str, end_month: str) -> pd.DataFrame:
    """Load the four analysis variables for the sample window.

    Steps follow the article's ``load_data``: keep the four series, clean the numbers, sort by
    date, forward-fill quarterly GDP to monthly, and drop months with a missing value.
    Repeated months in the source file are kept once, and the sample is limited to
    ``start_month`` .. ``end_month``.

    Args:
        path: BTS Monthly Transportation Statistics CSV.
        start_month: First month kept (ISO date).
        end_month: Last month kept (ISO date).

    Returns:
        One row per month with columns Date, Miles_Traveled, Gas_Price, Unemployment (percent)
        and GDP.
    """
    raw = pd.read_csv(path, usecols=list(RAW_TO_SHORT))
    df = raw.rename(columns=RAW_TO_SHORT)[list(RAW_TO_SHORT.values())]
    df[DATE] = parse_bts_dates(df[DATE])
    for column in (MILES, GAS, UNEMPLOYMENT, GDP):
        df[column] = clean_numeric(df[column])
    df[UNEMPLOYMENT] = convert_unemployment_to_percent(df[UNEMPLOYMENT])

    df = df.drop_duplicates().sort_values(DATE).reset_index(drop=True)
    df[GDP] = df[GDP].ffill()
    in_window = df[DATE].between(pd.Timestamp(start_month), pd.Timestamp(end_month))
    return df[in_window].dropna().reset_index(drop=True)


def count_months_between(dates: pd.Series, reference: pd.Timestamp) -> pd.Series:
    """Whole calendar months from ``reference`` to each date (negative before it).

    Args:
        dates: Month dates.
        reference: Reference month.

    Returns:
        Integer month offsets.
    """
    return (dates.dt.year - reference.year) * MONTHS_PER_YEAR + dates.dt.month - reference.month


def create_features(df: pd.DataFrame, covid_onset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add log transforms, the COVID dummy and spline terms; build month dummies.

    Args:
        df: Output of :func:`load_data`.
        covid_onset: First COVID month (ISO date).

    Returns:
        The frame with feature columns added (a copy) and the month fixed-effect dummies
        (January is the omitted month).
    """
    out = df.copy()
    out[LOG_MILES] = np.log(out[MILES])
    out[LOG_GAS] = np.log(out[GAS])
    out[LOG_GDP] = np.log(out[GDP])
    out[MONTH] = out[DATE].dt.month.astype(str)
    month_dummies = pd.get_dummies(out[MONTH], prefix=MONTH, drop_first=True)

    onset = pd.Timestamp(covid_onset)
    out[COVID] = (out[DATE] >= onset).astype(int)
    out[MONTHS_FROM_ONSET] = count_months_between(out[DATE], onset)
    out[SPLINE1] = out[MONTHS_FROM_ONSET]
    out[SPLINE2] = (out[MONTHS_FROM_ONSET] > 0) * out[MONTHS_FROM_ONSET]
    out[SPLINE1_SQ] = out[SPLINE1] ** 2
    out[SPLINE2_SQ] = out[SPLINE2] ** 2
    return out, month_dummies


def compute_sha256(path: Path | str) -> str:
    """Return the hex SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_bts_csv(url: str = BTS_CSV_URL) -> bytes:
    """Download the BTS Monthly Transportation Statistics CSV.

    Args:
        url: CSV export URL.

    Returns:
        Raw file bytes.
    """
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310
        return response.read()


def fetch_bts_data(
    path: Path | str,
    downloader: Callable[[], bytes] = download_bts_csv,
    expected_sha256: str = DATA_FILE_SHA256,
) -> tuple[Path, bool]:
    """Download the BTS file to ``path`` and compare it with the bundled snapshot.

    Args:
        path: Destination file; parent folders are created.
        downloader: Returns the file bytes (replace in tests to stay offline).
        expected_sha256: Checksum of the bundled snapshot.

    Returns:
        The path written and whether its SHA-256 equals ``expected_sha256``. A mismatch is
        expected once BTS publishes new months or revisions.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(downloader())
    matches = compute_sha256(target) == expected_sha256
    if not matches:
        logger.warning("Downloaded file differs from the bundled snapshot (BTS revisions).")
    return target, matches
