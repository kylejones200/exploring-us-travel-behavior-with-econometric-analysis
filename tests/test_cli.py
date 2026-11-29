"""CLI tests on the bundled BTS file (offline) and on a synthetic file."""

import logging

import pytest

from travel_behavior.cli import build_config, main, parse_args, run_analysis
from travel_behavior.config import AnalysisConfig


@pytest.fixture(scope="module")
def bundled_numbers(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    config = AnalysisConfig(figures_dir=out / "figures", tables_dir=out / "outputs")
    return run_analysis(config)


def test_bundled_data_reproduces_article_sample(bundled_numbers):
    n = bundled_numbers
    assert n["n_obs"] == 70  # article: 70 monthly observations
    # Values from the bundled 2026-11-29 BTS download (see README for the article's values).
    assert n["controlled_unemployment"] == pytest.approx(-0.025, abs=0.001)
    assert n["controlled_unemployment_p"] < 0.001
    assert n["controlled_r2"] == pytest.approx(0.868, abs=0.001)
    assert n["gdp_unemployment"] == pytest.approx(-0.025, abs=0.001)
    assert n["gdp_gas_p"] > 0.05 and n["gdp_gdp_p"] > 0.05
    assert n["covid_dummy_p"] == pytest.approx(0.086, abs=0.001)
    assert n["naive_r2"] == pytest.approx(0.303, abs=0.001)


def test_cli_overrides_reach_config():
    cfg = build_config(
        parse_args(["--cov-type", "HC1", "--rd-order", "1", "--end-month", "2024-12-01"])
    )
    assert cfg.cov_type == "HC1"
    assert cfg.rd_polynomial_order == 1
    assert cfg.end_month == "2024-12-01"


def test_cli_writes_reported_lines_to_output_log(caplog, tmp_path, current_layout_csv):
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    main(
        [
            "--data",
            str(current_layout_csv),
            "--figures-dir",
            str(tmp_path / "figures"),
            "--tables-dir",
            str(tmp_path / "outputs"),
            "--output-log",
            str(output_log),
        ]
    )
    text = output_log.read_text(encoding="utf-8")
    assert "Sample: 92 monthly observations, 2018-01 to 2025-08" in text
    assert "Model 2: Controlled" in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
    assert str(tmp_path) not in text  # no absolute paths in the results file
    assert sorted(p.name for p in (tmp_path / "figures").iterdir()) == [
        "fig1_gas_vs_miles.png",
        "fig2_time_series_covid.png",
        "fig3_unemployment_vs_miles.png",
    ]
    assert (tmp_path / "outputs" / "model_results.txt").exists()
