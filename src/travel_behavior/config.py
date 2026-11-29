"""Run settings, file locations and column names for the travel-behavior analysis.

Every default in :class:`AnalysisConfig` is the article's value, so
``python -m travel_behavior`` reproduces the article's models on the bundled BTS file.
"""

from dataclasses import dataclass
from pathlib import Path

# Repository layout: this file is src/travel_behavior/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "figures"
TABLES_DIR = REPO_ROOT / "outputs"  # summary tables and full model summaries (not committed)

# Bureau of Transportation Statistics, Monthly Transportation Statistics (Socrata id crem-w557).
BTS_CSV_URL = "https://data.bts.gov/api/views/crem-w557/rows.csv?accessType=DOWNLOAD"
DATA_FILE = DATA_DIR / "Monthly_Transportation_Statistics_20261129.csv"
# SHA-256 of the bundled download (2026-11-29). BTS revises past months, so later
# downloads have a different checksum.
DATA_FILE_SHA256 = "3f3306e86b3473fb31453074c5aa1cf96a9a188deafc8e14c44b5e703b4535c8"

# Source columns in the BTS file and the short names the analysis uses.
RAW_DATE = "Date"
RAW_MILES = "Highway Vehicle Miles Traveled - All Systems"  # vehicle miles per month
RAW_GAS = "Highway Fuel Price - Regular Gasoline"  # dollars per gallon
RAW_UNEMPLOYMENT = "Unemployment Rate - Seasonally Adjusted"  # percent or fraction (see data.py)
RAW_GDP = "Real Gross Domestic Product - Seasonally Adjusted"  # chained dollars, quarterly

DATE = "Date"
MILES = "Miles_Traveled"
GAS = "Gas_Price"
UNEMPLOYMENT = "Unemployment"  # percent
GDP = "GDP"
RAW_TO_SHORT = {
    RAW_DATE: DATE,
    RAW_MILES: MILES,
    RAW_GAS: GAS,
    RAW_UNEMPLOYMENT: UNEMPLOYMENT,
    RAW_GDP: GDP,
}

# Derived feature columns.
LOG_MILES = "log_miles"
LOG_GAS = "log_gas"
LOG_GDP = "log_gdp"
MONTH = "Month"
COVID = "COVID"  # 1 from the COVID onset month on
LOG_GAS_COVID = "log_gas_COVID"  # log gas price interacted with the COVID dummy
MONTHS_FROM_ONSET = "t"  # months relative to the COVID onset month
SPLINE1 = "spline1"
SPLINE2 = "spline2"
SPLINE1_SQ = "spline1_sq"
SPLINE2_SQ = "spline2_sq"
CONSTANT = "const"  # name statsmodels gives the intercept column

# BTS has published the date column in two layouts: the article's 2025 download used the
# first, the current download uses the second.
DATE_FORMATS = ("%Y %b %d %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p")
MONTHS_PER_YEAR = 12
PERCENT_PER_FRACTION = 100.0  # the current BTS file stores unemployment as a fraction (0.04)


@dataclass(frozen=True)
class AnalysisConfig:
    """Settings for one end-to-end run of the article's analysis.

    Attributes:
        data_path: BTS Monthly Transportation Statistics CSV.
        start_month: First month of the sample (ISO date, first of month).
        end_month: Last month of the sample (ISO date, first of month); August 2025 is the
            article's last month.
        covid_onset: First month of the COVID period (ISO date, first of month).
        cov_type: ``statsmodels`` covariance estimator for every OLS fit; ``"nonrobust"`` is
            what the article's code uses, ``"HC1"`` gives heteroskedasticity-robust errors.
        rd_polynomial_order: Order of the time polynomial fitted on each side of the COVID
            onset in the regression-discontinuity estimate (2 = quadratic).
        figures_dir: Folder for the three article figures.
        tables_dir: Folder for summary statistics, correlations and full model summaries.
    """

    data_path: Path = DATA_FILE
    start_month: str = "2018-01-01"
    end_month: str = "2025-08-01"
    covid_onset: str = "2020-03-01"
    cov_type: str = "nonrobust"
    rd_polynomial_order: int = 2
    figures_dir: Path = FIGURES_DIR
    tables_dir: Path = TABLES_DIR
