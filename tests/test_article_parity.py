"""Parity: the article's published code and the package give the same estimates."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from travel_behavior.config import COVID, LOG_GAS, LOG_GDP, UNEMPLOYMENT
from travel_behavior.data import create_features, load_data
from travel_behavior.models import (
    fit_controlled_model,
    fit_covid_model,
    fit_gdp_model,
    fit_naive_model,
    fit_spline_model,
)

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute the article's code fence (it defines functions; main() is not called)."""
    blocks = re.findall(r"```python\n(.*?)```", ARTICLE.read_text(encoding="utf-8"), re.S)
    assert len(blocks) == 1
    namespace: dict = {"__name__": "article"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(blocks[0], namespace)  # noqa: S102 - trusted, repo-local article code
    return namespace


# The article listing calls dropna(inplace=True), which pandas 3.1 deprecates.
@pytest.mark.filterwarnings("ignore:The inplace keyword")
def test_parity_on_article_layout_file(article_namespace, article_layout_csv):
    # The article's code uses the whole file; give the package a window covering all of it.
    ns = article_namespace
    a_df, a_dummies = ns["create_features"](ns["load_data"](article_layout_csv))
    p_df, p_dummies = create_features(
        load_data(article_layout_csv, "1900-01-01", "2100-01-01"), "2020-03-01"
    )
    assert len(a_df) == len(p_df)
    pairs = [
        (ns["run_controlled_model"](a_df, a_dummies), fit_controlled_model(p_df, p_dummies)),
        (ns["run_gdp_model"](a_df, a_dummies), fit_gdp_model(p_df, p_dummies)),
        (ns["run_covid_model"](a_df, a_dummies), fit_covid_model(p_df, p_dummies)),
    ]
    for article_fit, package_fit in pairs:
        for name in (LOG_GAS, UNEMPLOYMENT):
            assert package_fit.params[name] == pytest.approx(article_fit.params[name], rel=1e-9)
            assert package_fit.pvalues[name] == pytest.approx(article_fit.pvalues[name], rel=1e-6)
    assert pairs[1][1].params[LOG_GDP] == pytest.approx(pairs[1][0].params[LOG_GDP], rel=1e-9)
    assert pairs[2][1].params[COVID] == pytest.approx(pairs[2][0].params[COVID], rel=1e-9)
    naive_a, naive_p = ns["run_naive_model"](a_df), fit_naive_model(p_df)
    assert naive_p.params.to_numpy() == pytest.approx(naive_a.params.to_numpy(), rel=1e-9)
    spline_a, spline_p = ns["run_spline_model"](a_df), fit_spline_model(p_df)
    assert spline_p.params.to_numpy() == pytest.approx(spline_a.params.to_numpy(), rel=1e-9)
