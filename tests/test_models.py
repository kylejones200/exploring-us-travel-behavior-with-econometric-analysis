"""Model tests on synthetic data with known coefficients."""

import numpy as np
import pandas as pd
import pytest

from travel_behavior.config import COVID, LOG_GAS, LOG_MILES, MONTHS_FROM_ONSET, UNEMPLOYMENT
from travel_behavior.data import create_features, load_data
from travel_behavior.models import (
    build_discontinuity_design,
    convert_log_effect_to_percent,
    estimate_covid_discontinuity,
    fit_controlled_model,
    fit_covid_model,
    fit_gdp_model,
    fit_naive_model,
    fit_spline_model,
    run_chow_test,
)

from .conftest import TRUE_GAS_ELASTICITY, TRUE_UNEMPLOYMENT_EFFECT


@pytest.fixture
def features(current_layout_csv):
    return create_features(load_data(current_layout_csv, "2018-01-01", "2025-08-01"), "2020-03-01")


def test_controlled_model_recovers_true_coefficients(features):
    df, dummies = features
    result = fit_controlled_model(df, dummies)
    assert result.params[LOG_GAS] == pytest.approx(TRUE_GAS_ELASTICITY, abs=0.01)
    assert result.params[UNEMPLOYMENT] == pytest.approx(TRUE_UNEMPLOYMENT_EFFECT, abs=0.001)
    assert result.rsquared > 0.99


def test_gdp_and_covid_models_keep_unemployment_effect(features):
    df, dummies = features
    for result in (fit_gdp_model(df, dummies), fit_covid_model(df, dummies)):
        assert result.params[UNEMPLOYMENT] == pytest.approx(TRUE_UNEMPLOYMENT_EFFECT, abs=0.002)
    # No break in the fixture, so the COVID dummy is near zero.
    assert abs(fit_covid_model(df, dummies).params[COVID]) < 0.05


def test_naive_and_spline_models_fit(features):
    df, _ = features
    assert fit_naive_model(df).nobs == len(df)
    spline = fit_spline_model(df)
    assert len(spline.fittedvalues) == len(df)


def test_robust_covariance_changes_errors_not_estimates(features):
    df, dummies = features
    plain = fit_controlled_model(df, dummies)
    robust = fit_controlled_model(df, dummies, cov_type="HC1")
    assert robust.params[LOG_GAS] == pytest.approx(plain.params[LOG_GAS])
    assert robust.bse[LOG_GAS] != pytest.approx(plain.bse[LOG_GAS])


def make_break_frame(jump: float, trend: float = 0.001) -> pd.DataFrame:
    """Linear trend in log miles (per month) with a level shift of ``jump`` at t = 0."""
    rng = np.random.default_rng(3)
    t = np.arange(-26, 44)
    covid = (t >= 0).astype(int)
    log_gas = np.log(rng.uniform(2, 4, len(t)))
    log_miles = 26.0 + trend * t + jump * covid + rng.normal(0, 0.01, len(t))
    return pd.DataFrame(
        {MONTHS_FROM_ONSET: t, COVID: covid, LOG_GAS: log_gas, LOG_MILES: log_miles}
    )


def test_discontinuity_recovers_jump():
    df = make_break_frame(-0.10)
    result = estimate_covid_discontinuity(df, order=2)
    assert result.params[COVID] == pytest.approx(-0.10, abs=0.02)
    assert list(build_discontinuity_design(df, 1).columns) == [COVID, "t^1", "t^1_x_COVID"]


def test_chow_test_detects_break_and_not_its_absence():
    # No trend, so a regression on log gas alone is correctly specified without the shift.
    with_break = run_chow_test(make_break_frame(-0.10, trend=0.0))
    without = run_chow_test(make_break_frame(0.0, trend=0.0))
    assert with_break.f_stat > 50 and with_break.p_value < 1e-6
    assert without.p_value > 0.01
    assert with_break.df_num == 2 and with_break.df_den == 70 - 4


def test_convert_log_effect_to_percent():
    # The article reports a COVID dummy of -0.242 log points as a -21.5% effect.
    assert convert_log_effect_to_percent(-0.2423) == pytest.approx(-0.215, abs=5e-4)
