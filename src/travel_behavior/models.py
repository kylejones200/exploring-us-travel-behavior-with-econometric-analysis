"""The article's regressions: naive, controlled, GDP, COVID, spline, discontinuity and Chow test."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from travel_behavior.config import (
    COVID,
    GAS,
    LOG_GAS,
    LOG_GAS_COVID,
    LOG_GDP,
    LOG_MILES,
    MILES,
    MONTHS_FROM_ONSET,
    SPLINE1,
    SPLINE1_SQ,
    SPLINE2,
    SPLINE2_SQ,
    UNEMPLOYMENT,
)

OLS_COV_TYPE = "nonrobust"


def fit_ols(
    y: pd.Series, X: pd.DataFrame, cov_type: str = OLS_COV_TYPE
) -> RegressionResultsWrapper:
    """Fit OLS of ``y`` on ``X`` plus an intercept.

    Args:
        y: Dependent variable.
        X: Regressors (dummy columns are cast to float).
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results.
    """
    return sm.OLS(y, sm.add_constant(X.astype(float))).fit(cov_type=cov_type)


def fit_naive_model(df: pd.DataFrame, cov_type: str = OLS_COV_TYPE) -> RegressionResultsWrapper:
    """Model 1: miles traveled on gas price, no controls.

    Args:
        df: Feature frame from :func:`travel_behavior.data.create_features`.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results (levels: vehicle miles per dollar per gallon).
    """
    return fit_ols(df[MILES], df[[GAS]], cov_type)


def fit_controlled_model(
    df: pd.DataFrame, month_dummies: pd.DataFrame, cov_type: str = OLS_COV_TYPE
) -> RegressionResultsWrapper:
    """Model 2: log miles on log gas price, unemployment and month fixed effects.

    Args:
        df: Feature frame.
        month_dummies: Month fixed-effect dummies.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results; the log gas coefficient is a price elasticity.
    """
    X = pd.concat([df[[LOG_GAS, UNEMPLOYMENT]], month_dummies], axis=1)
    return fit_ols(df[LOG_MILES], X, cov_type)


def fit_gdp_model(
    df: pd.DataFrame, month_dummies: pd.DataFrame, cov_type: str = OLS_COV_TYPE
) -> RegressionResultsWrapper:
    """Model 3: Model 2 plus log real GDP.

    Args:
        df: Feature frame.
        month_dummies: Month fixed-effect dummies.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results.
    """
    X = pd.concat([df[[LOG_GAS, UNEMPLOYMENT, LOG_GDP]], month_dummies], axis=1)
    return fit_ols(df[LOG_MILES], X, cov_type)


def fit_covid_model(
    df: pd.DataFrame, month_dummies: pd.DataFrame, cov_type: str = OLS_COV_TYPE
) -> RegressionResultsWrapper:
    """Model 4: Model 2 plus a COVID dummy and its interaction with log gas price.

    Args:
        df: Feature frame.
        month_dummies: Month fixed-effect dummies.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results.
    """
    X = pd.concat(
        [
            df[[LOG_GAS, UNEMPLOYMENT, COVID]],
            (df[LOG_GAS] * df[COVID]).rename(LOG_GAS_COVID),
            month_dummies,
        ],
        axis=1,
    )
    return fit_ols(df[LOG_MILES], X, cov_type)


def fit_spline_model(df: pd.DataFrame, cov_type: str = OLS_COV_TYPE) -> RegressionResultsWrapper:
    """Model 5: quadratic spline in months from the COVID onset, plus unemployment.

    Args:
        df: Feature frame.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results; ``fittedvalues`` is the spline fit drawn in Figure 2.
    """
    X = df[[SPLINE1, SPLINE1_SQ, SPLINE2, SPLINE2_SQ, UNEMPLOYMENT]]
    return fit_ols(df[LOG_MILES], X, cov_type)


def build_discontinuity_design(df: pd.DataFrame, order: int) -> pd.DataFrame:
    """Regressors for a regression discontinuity at the COVID onset.

    A polynomial of degree ``order`` in months from the onset is fitted separately on each
    side (powers and their interactions with the COVID dummy), so the COVID coefficient is
    the jump at the onset.

    Args:
        df: Feature frame.
        order: Polynomial degree on each side of the onset.

    Returns:
        Design matrix without the intercept.
    """
    t = df[MONTHS_FROM_ONSET].astype(float)
    columns: dict[str, pd.Series] = {COVID: df[COVID].astype(float)}
    for power in range(1, order + 1):
        columns[f"t^{power}"] = t**power
        columns[f"t^{power}_x_{COVID}"] = t**power * df[COVID]
    return pd.DataFrame(columns, index=df.index)


def estimate_covid_discontinuity(
    df: pd.DataFrame, order: int, cov_type: str = OLS_COV_TYPE
) -> RegressionResultsWrapper:
    """Regression discontinuity estimate of the jump in log miles at the COVID onset.

    Args:
        df: Feature frame.
        order: Polynomial degree on each side of the onset.
        cov_type: ``statsmodels`` covariance estimator.

    Returns:
        Fitted results; ``params["COVID"]`` is the jump in log miles.
    """
    return fit_ols(df[LOG_MILES], build_discontinuity_design(df, order), cov_type)


@dataclass(frozen=True)
class ChowResult:
    """Chow test for a structural break.

    Attributes:
        f_stat: F statistic.
        p_value: Upper-tail probability of ``f_stat`` under F(df_num, df_den).
        df_num: Numerator degrees of freedom (parameters per regime).
        df_den: Denominator degrees of freedom (n - 2k).
    """

    f_stat: float
    p_value: float
    df_num: int
    df_den: int


def run_chow_test(df: pd.DataFrame, regressors: Sequence[str] = (LOG_GAS,)) -> ChowResult:
    """Chow test of log miles on ``regressors`` with the break at the COVID onset.

    Args:
        df: Feature frame (the COVID column splits the sample).
        regressors: Right-hand-side columns; an intercept is added.

    Returns:
        The test statistic and its p-value.
    """
    y = df[LOG_MILES]
    X = sm.add_constant(df[list(regressors)].astype(float))
    before = df[COVID] == 0
    pooled_ssr = sm.OLS(y, X).fit().ssr
    split_ssr = sm.OLS(y[before], X[before]).fit().ssr + sm.OLS(y[~before], X[~before]).fit().ssr
    k = X.shape[1]
    df_den = len(df) - 2 * k
    f_stat = ((pooled_ssr - split_ssr) / k) / (split_ssr / df_den)
    return ChowResult(
        f_stat=float(f_stat),
        p_value=float(stats.f.sf(f_stat, k, df_den)),
        df_num=k,
        df_den=df_den,
    )


def convert_log_effect_to_percent(coefficient: float) -> float:
    """Percent change implied by a coefficient on a log outcome, ``exp(b) - 1``.

    Args:
        coefficient: Coefficient of a dummy on a log dependent variable.

    Returns:
        Proportional change (multiply by 100 for percent).
    """
    return float(np.expm1(coefficient))
