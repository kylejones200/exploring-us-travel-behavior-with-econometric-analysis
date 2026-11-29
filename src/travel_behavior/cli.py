"""Command line entry point: fit the article's models and log the key numbers."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from statsmodels.stats.stattools import durbin_watson

from travel_behavior.config import (
    COVID,
    DATE,
    GAS,
    LOG_GAS,
    LOG_GAS_COVID,
    LOG_GDP,
    OUTPUT_LOG,
    REPO_ROOT,
    UNEMPLOYMENT,
    AnalysisConfig,
)
from travel_behavior.data import create_features, load_data
from travel_behavior.models import (
    convert_log_effect_to_percent,
    estimate_covid_discontinuity,
    fit_controlled_model,
    fit_covid_model,
    fit_gdp_model,
    fit_naive_model,
    fit_spline_model,
    run_chow_test,
)
from travel_behavior.plotting import create_figures
from travel_behavior.reporting import export_results

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
MONTH_FORMAT = "%Y-%m"
PERCENT = 100.0  # proportion to percent for display

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="travel_behavior", description=__doc__)
    parser.add_argument("--data", type=Path, default=defaults.data_path, help="BTS CSV file.")
    parser.add_argument("--start-month", default=defaults.start_month)
    parser.add_argument("--end-month", default=defaults.end_month)
    parser.add_argument("--covid-onset", default=defaults.covid_onset)
    parser.add_argument(
        "--cov-type",
        default=defaults.cov_type,
        help="statsmodels covariance type for every OLS fit (e.g. nonrobust, HC1).",
    )
    parser.add_argument("--rd-order", type=int, default=defaults.rd_polynomial_order)
    parser.add_argument("--figures-dir", type=Path, default=defaults.figures_dir)
    parser.add_argument("--tables-dir", type=Path, default=defaults.tables_dir)
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of :func:`parse_args`.

    Returns:
        Configuration with command line overrides applied.
    """
    return AnalysisConfig(
        data_path=args.data,
        start_month=args.start_month,
        end_month=args.end_month,
        covid_onset=args.covid_onset,
        cov_type=args.cov_type,
        rd_polynomial_order=args.rd_order,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
    )


def describe_path(path: Path) -> str:
    """Path relative to the repository root when inside it, else the bare file name.

    Args:
        path: File or folder.

    Returns:
        A path string without personal directories.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return path.name


def run_analysis(config: AnalysisConfig) -> dict[str, float]:
    """Fit every model in the article, draw the figures and log the headline numbers.

    Args:
        config: Run settings.

    Returns:
        Key estimates keyed by ``<model>_<quantity>``.
    """
    df, month_dummies = create_features(
        load_data(config.data_path, config.start_month, config.end_month), config.covid_onset
    )
    cov = config.cov_type
    naive = fit_naive_model(df, cov)
    controlled = fit_controlled_model(df, month_dummies, cov)
    with_gdp = fit_gdp_model(df, month_dummies, cov)
    covid = fit_covid_model(df, month_dummies, cov)
    spline = fit_spline_model(df, cov)
    discontinuity = estimate_covid_discontinuity(df, config.rd_polynomial_order, cov)
    chow = run_chow_test(df)
    models = {
        "Naive Regression": naive,
        "Controlled Model": controlled,
        "Model with GDP": with_gdp,
        "COVID Model": covid,
        "Spline Model": spline,
        "COVID Discontinuity": discontinuity,
    }

    numbers = {
        "n_obs": float(len(df)),
        "naive_gas": float(naive.params[GAS]),
        "naive_gas_p": float(naive.pvalues[GAS]),
        "naive_r2": float(naive.rsquared),
        "controlled_gas": float(controlled.params[LOG_GAS]),
        "controlled_gas_p": float(controlled.pvalues[LOG_GAS]),
        "controlled_unemployment": float(controlled.params[UNEMPLOYMENT]),
        "controlled_unemployment_p": float(controlled.pvalues[UNEMPLOYMENT]),
        "controlled_r2": float(controlled.rsquared),
        "gdp_gas": float(with_gdp.params[LOG_GAS]),
        "gdp_gas_p": float(with_gdp.pvalues[LOG_GAS]),
        "gdp_gdp": float(with_gdp.params[LOG_GDP]),
        "gdp_gdp_p": float(with_gdp.pvalues[LOG_GDP]),
        "gdp_unemployment": float(with_gdp.params[UNEMPLOYMENT]),
        "gdp_unemployment_p": float(with_gdp.pvalues[UNEMPLOYMENT]),
        "covid_dummy": float(covid.params[COVID]),
        "covid_dummy_p": float(covid.pvalues[COVID]),
        "covid_gas_interaction": float(covid.params[LOG_GAS_COVID]),
        "covid_unemployment_p": float(covid.pvalues[UNEMPLOYMENT]),
        "spline_r2": float(spline.rsquared),
        "rd_jump": float(discontinuity.params[COVID]),
        "rd_jump_p": float(discontinuity.pvalues[COVID]),
        "chow_f": chow.f_stat,
        "chow_p": chow.p_value,
    }
    log_report(df, numbers, {name: durbin_watson(m.resid) for name, m in models.items()}, config)

    figures = create_figures(df, spline.fittedvalues, config.covid_onset, config.figures_dir)
    tables = export_results(df, models, config.tables_dir)
    logger.info("Figures: %s", ", ".join(describe_path(p) for p in figures))
    logger.info("Tables: %s", ", ".join(describe_path(p) for p in tables))
    return numbers


def log_report(
    df: pd.DataFrame,
    numbers: dict[str, float],
    durbin_watson_by_model: dict[str, float],
    config: AnalysisConfig,
) -> None:
    """Log the article's headline numbers, one model per block.

    Args:
        df: Feature frame (for the sample range).
        numbers: Output of :func:`run_analysis`.
        durbin_watson_by_model: Durbin-Watson statistic of each model's residuals.
        config: Run settings.
    """
    n = numbers
    first, last = df[DATE].min().strftime(MONTH_FORMAT), df[DATE].max().strftime(MONTH_FORMAT)
    logger.info("Data: %s", describe_path(Path(config.data_path)))
    logger.info("Sample: %d monthly observations, %s to %s", int(n["n_obs"]), first, last)
    logger.info("Standard errors: %s", config.cov_type)
    logger.info("")
    logger.info("Model 1: Naive regression (miles traveled on gas price)")
    logger.info(
        "  gas price coefficient: %.3e  (p = %.2e)  R2 = %.3f",
        n["naive_gas"],
        n["naive_gas_p"],
        n["naive_r2"],
    )
    logger.info("Model 2: Controlled (log-log, unemployment, month fixed effects)")
    logger.info(
        "  gas price elasticity: %+.3f  (p = %.3f)", n["controlled_gas"], n["controlled_gas_p"]
    )
    logger.info(
        "  unemployment coefficient: %+.4f  (p = %.2e)",
        n["controlled_unemployment"],
        n["controlled_unemployment_p"],
    )
    logger.info("  R2 = %.3f", n["controlled_r2"])
    logger.info("Model 3: Adding GDP")
    logger.info("  gas price elasticity: %+.3f  (p = %.3f)", n["gdp_gas"], n["gdp_gas_p"])
    logger.info("  GDP elasticity: %+.3f  (p = %.3f)", n["gdp_gdp"], n["gdp_gdp_p"])
    logger.info(
        "  unemployment coefficient: %+.4f  (p = %.2e)",
        n["gdp_unemployment"],
        n["gdp_unemployment_p"],
    )
    logger.info("Model 4: COVID dummy and log gas x COVID")
    logger.info(
        "  COVID dummy: %+.3f log points = %+.1f%%  (p = %.3f)",
        n["covid_dummy"],
        convert_log_effect_to_percent(n["covid_dummy"]) * PERCENT,
        n["covid_dummy_p"],
    )
    logger.info("  log gas x COVID: %+.3f", n["covid_gas_interaction"])
    logger.info("  unemployment p-value: %.2e", n["covid_unemployment_p"])
    logger.info("Model 5: Quadratic spline around the COVID onset, plus unemployment")
    logger.info("  R2 = %.3f", n["spline_r2"])
    logger.info(
        "Regression discontinuity at %s (order-%d polynomial each side)",
        pd.Timestamp(config.covid_onset).strftime(MONTH_FORMAT),
        config.rd_polynomial_order,
    )
    logger.info(
        "  jump in log miles: %+.3f  (p = %.3f)",
        n["rd_jump"],
        n["rd_jump_p"],
    )
    logger.info("Chow test (log miles on log gas price, break at the COVID onset)")
    logger.info("  F = %.2f  (p = %.4f)", n["chow_f"], n["chow_p"])
    logger.info("Durbin-Watson")
    for name, value in durbin_watson_by_model.items():
        logger.info("  %s: %.3f", name, value)
    logger.info("")


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's analysis from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args))
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
