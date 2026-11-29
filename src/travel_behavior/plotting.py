"""The article's three figures, drawn with the shared article style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from travel_behavior.config import DATE, GAS, LOG_MILES, MILES, UNEMPLOYMENT

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
GAS_VS_MILES_FILE = "fig1_gas_vs_miles.png"
TIME_SERIES_FILE = "fig2_time_series_covid.png"
UNEMPLOYMENT_FILE = "fig3_unemployment_vs_miles.png"

MILES_PER_BILLION = 1e9  # axis shows billions of vehicle miles
SCATTER_SIZE_POINTS = 30
SCATTER_ALPHA = 0.6
PRE_COVID_ALPHA = 0.5
SERIES_ALPHA = 0.7
LINE_WIDTH_POINTS = 1.5
FIT_LINE_WIDTH_POINTS = 2.0
FIT_LINE_POINTS = 100  # x positions used to draw the linear fit
LINEAR_DEGREE = 1
SCATTER_FIGSIZE_INCHES = (8, 5)
SERIES_FIGSIZE_INCHES = (10, 5)
FIT_GRAY = "gray"
COVID_RED = "red"  # the article marks the COVID period in red


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save and close a figure.

    Args:
        fig: Figure to save.
        path: Output image path.

    Returns:
        The path written.
    """
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_gas_vs_miles(df: pd.DataFrame, path: Path) -> Path:
    """Figure 1: scatter of gas price against monthly vehicle miles.

    Args:
        df: Feature frame.
        path: Output image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE_INCHES)
    ax.scatter(
        df[GAS],
        df[MILES] / MILES_PER_BILLION,
        color="black",
        alpha=SCATTER_ALPHA,
        s=SCATTER_SIZE_POINTS,
    )
    ax.set_xlabel("Gas Price ($/gallon)")
    ax.set_ylabel("Vehicle Miles Traveled (billions)")
    ax.set_title("Gas Price vs. Miles Traveled")
    return save_figure(fig, path)


def plot_time_series_with_break(
    df: pd.DataFrame, spline_fit: pd.Series, covid_onset: str, path: Path
) -> Path:
    """Figure 2: log miles over time with the spline fit and the COVID onset.

    Args:
        df: Feature frame.
        spline_fit: Fitted values of the spline model.
        covid_onset: First COVID month (ISO date).
        path: Output image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=SERIES_FIGSIZE_INCHES)
    ax.plot(
        df[DATE],
        df[LOG_MILES],
        label="Observed",
        color="black",
        lw=LINE_WIDTH_POINTS,
        alpha=SERIES_ALPHA,
    )
    ax.plot(
        df[DATE], spline_fit, label="Spline Fit", color=FIT_GRAY, ls="--", lw=FIT_LINE_WIDTH_POINTS
    )
    ax.axvline(
        pd.Timestamp(covid_onset),
        color=COVID_RED,
        ls=":",
        lw=FIT_LINE_WIDTH_POINTS,
        alpha=SERIES_ALPHA,
        label="COVID-19",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Log(Vehicle Miles Traveled)")
    ax.set_title("Time Series with COVID Structural Break")
    ax.legend()
    return save_figure(fig, path)


def plot_unemployment_vs_miles(df: pd.DataFrame, covid_onset: str, path: Path) -> Path:
    """Figure 3: unemployment against log miles, pre-COVID and COVID era, with a linear fit.

    Args:
        df: Feature frame.
        covid_onset: First COVID month (ISO date).
        path: Output image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE_INCHES)
    pre_covid = df[DATE] < pd.Timestamp(covid_onset)
    ax.scatter(
        df.loc[pre_covid, UNEMPLOYMENT],
        df.loc[pre_covid, LOG_MILES],
        color="black",
        alpha=PRE_COVID_ALPHA,
        s=SCATTER_SIZE_POINTS,
        label="Pre-COVID",
    )
    ax.scatter(
        df.loc[~pre_covid, UNEMPLOYMENT],
        df.loc[~pre_covid, LOG_MILES],
        color=COVID_RED,
        alpha=SCATTER_ALPHA,
        s=SCATTER_SIZE_POINTS,
        label="COVID Era",
    )
    line = np.poly1d(np.polyfit(df[UNEMPLOYMENT], df[LOG_MILES], LINEAR_DEGREE))
    x_line = np.linspace(df[UNEMPLOYMENT].min(), df[UNEMPLOYMENT].max(), FIT_LINE_POINTS)
    ax.plot(
        x_line, line(x_line), color=FIT_GRAY, ls="--", lw=FIT_LINE_WIDTH_POINTS, label="Linear Fit"
    )
    ax.set_xlabel("Unemployment Rate (%)")
    ax.set_ylabel("Log(Vehicle Miles Traveled)")
    ax.set_title("Unemployment Rate vs. Miles Traveled")
    ax.legend()
    return save_figure(fig, path)


def create_figures(
    df: pd.DataFrame, spline_fit: pd.Series, covid_onset: str, output_dir: Path
) -> list[Path]:
    """Draw all three article figures.

    Args:
        df: Feature frame.
        spline_fit: Fitted values of the spline model.
        covid_onset: First COVID month (ISO date).
        output_dir: Folder for the images; created if missing.

    Returns:
        Paths written, in figure order.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(STYLE_PATH)
    return [
        plot_gas_vs_miles(df, output_dir / GAS_VS_MILES_FILE),
        plot_time_series_with_break(df, spline_fit, covid_onset, output_dir / TIME_SERIES_FILE),
        plot_unemployment_vs_miles(df, covid_onset, output_dir / UNEMPLOYMENT_FILE),
    ]
