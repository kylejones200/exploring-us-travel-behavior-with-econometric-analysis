"""Tests for loading, cleaning, features and the fetch helper."""

import hashlib

import pandas as pd
import pytest

from travel_behavior.config import (
    COVID,
    DATE,
    GAS,
    GDP,
    MONTHS_FROM_ONSET,
    SPLINE2,
    UNEMPLOYMENT,
)
from travel_behavior.data import (
    clean_numeric,
    convert_unemployment_to_percent,
    count_months_between,
    create_features,
    fetch_bts_data,
    load_data,
    parse_bts_dates,
)


def test_clean_numeric_strips_symbols():
    out = clean_numeric(pd.Series(["$2.50", "1,234", "4.1%", "n/a"]))
    assert out.iloc[:3].tolist() == [2.5, 1234.0, 4.1]
    assert pd.isna(out.iloc[3])


def test_parse_bts_dates_accepts_both_layouts():
    out = parse_bts_dates(pd.Series(["2018 Jan 01 12:00:00 AM", "03/01/2020 12:00:00 AM", "x"]))
    assert out.iloc[0] == pd.Timestamp("2018-01-01")
    assert out.iloc[1] == pd.Timestamp("2020-03-01")
    assert pd.isna(out.iloc[2])


def test_unemployment_fraction_becomes_percent():
    assert convert_unemployment_to_percent(pd.Series([0.04, 0.148])).tolist() == pytest.approx(
        [4.0, 14.8]
    )
    assert convert_unemployment_to_percent(pd.Series([4.0, 14.8])).tolist() == [4.0, 14.8]


@pytest.mark.parametrize("layout", ["current_layout_csv", "article_layout_csv"])
def test_load_data_window_units_and_gdp_fill(layout, request):
    df = load_data(request.getfixturevalue(layout), "2018-01-01", "2025-08-01")
    # 2018-01 .. 2025-08 inclusive is 92 months, all complete in the fixture.
    assert len(df) == 92
    assert df[DATE].min() == pd.Timestamp("2018-01-01")
    assert df[DATE].max() == pd.Timestamp("2025-08-01")
    assert df[UNEMPLOYMENT].between(3.0, 10.0).all()  # percent, not fraction
    assert df[GAS].between(2.0, 4.5).all()
    # GDP is quarterly in the source; months 2 and 3 of a quarter carry month 1's value.
    q = df.set_index(DATE)[GDP]
    assert q["2018-02-01"] == q["2018-01-01"] == q["2018-03-01"]
    assert q["2018-04-01"] != q["2018-01-01"]


def test_load_data_drops_incomplete_and_duplicate_months(current_layout_csv):
    raw = pd.read_csv(current_layout_csv)
    raw.loc[raw["Date"].str.startswith("06/01/2019"), raw.columns[2]] = None  # miles missing
    raw = pd.concat([raw, raw.iloc[[30]]])  # an exact repeated row, as BTS has for 2023-04
    raw.to_csv(current_layout_csv, index=False)
    df = load_data(current_layout_csv, "2018-01-01", "2025-08-01")
    assert len(df) == 91
    assert df[DATE].is_unique
    assert pd.Timestamp("2019-06-01") not in set(df[DATE])


def test_count_months_between():
    dates = pd.Series(pd.to_datetime(["2019-12-01", "2020-03-01", "2021-04-01"]))
    assert count_months_between(dates, pd.Timestamp("2020-03-01")).tolist() == [-3, 0, 13]


def test_create_features(current_layout_csv):
    df, dummies = create_features(
        load_data(current_layout_csv, "2018-01-01", "2025-08-01"), "2020-03-01"
    )
    onset = df[DATE] == pd.Timestamp("2020-03-01")
    assert df.loc[onset, MONTHS_FROM_ONSET].item() == 0
    assert df.loc[onset, COVID].item() == 1
    assert df.loc[df[DATE] < pd.Timestamp("2020-03-01"), COVID].eq(0).all()
    assert (df[SPLINE2] == df[MONTHS_FROM_ONSET].clip(lower=0)).all()
    assert dummies.shape[1] == 11  # twelve months, January dropped
    assert dummies.sum(axis=1).le(1).all()


def test_fetch_bts_data_writes_file_and_checks_hash(tmp_path):
    payload = b"Index,Date\n0,01/01/2018 12:00:00 AM\n"
    good = hashlib.sha256(payload).hexdigest()
    path, matches = fetch_bts_data(tmp_path / "sub" / "bts.csv", lambda: payload, good)
    assert path.read_bytes() == payload
    assert matches
    _, matches = fetch_bts_data(tmp_path / "bts.csv", lambda: payload, "0" * 64)
    assert not matches
