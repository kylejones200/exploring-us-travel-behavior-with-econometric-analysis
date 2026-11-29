"""Summary tables and full model summaries written next to the figures."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from statsmodels.regression.linear_model import RegressionResultsWrapper

from travel_behavior.config import GAS, GDP, MILES, UNEMPLOYMENT

SUMMARY_FILE = "summary_statistics.csv"
CORRELATION_FILE = "correlation_matrix.csv"
MODEL_RESULTS_FILE = "model_results.txt"
SUMMARY_COLUMNS = [MILES, GAS, UNEMPLOYMENT, GDP]
RULE_WIDTH = 80  # characters in the separator line under each model title


def export_results(
    df: pd.DataFrame, models: Mapping[str, RegressionResultsWrapper], output_dir: Path
) -> list[Path]:
    """Write summary statistics, the correlation matrix and every model summary.

    Args:
        df: Feature frame.
        models: Model title to fitted results, in report order.
        output_dir: Destination folder; created if missing.

    Returns:
        Paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / SUMMARY_FILE
    correlation_path = output_dir / CORRELATION_FILE
    results_path = output_dir / MODEL_RESULTS_FILE
    df[SUMMARY_COLUMNS].describe().to_csv(summary_path)
    df[SUMMARY_COLUMNS].corr().to_csv(correlation_path)
    sections = [
        f"MODEL {number}: {name}\n{'-' * RULE_WIDTH}\n{model.summary().as_text()}\n\n"
        for number, (name, model) in enumerate(models.items(), start=1)
    ]
    results_path.write_text("".join(sections), encoding="utf-8")
    return [summary_path, correlation_path, results_path]
