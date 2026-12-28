import datetime as dt

import numpy as np
import pandas as pd
import pytest

from japanhub import data, hub, model, rounds

WEEK = dt.date(2026, 12, 20)


@pytest.fixture
def forecast():
    values = np.linspace(0, 5, 23)
    return hub.table({k: {(v, p): values for v in data.TARGETS for p in data.LOCATIONS.location} for k in model.STEPS}, WEEK)


def save(t, tmp_path, name="2027-01-03-kawrydav-blend.csv"):
    folder = tmp_path / "kawrydav-blend"
    folder.mkdir(exist_ok=True)
    t.to_csv(folder / name, index=False)
    return folder / name


def test_deadline_is_11_pm_on_the_next_weekday():
    assert rounds.due(dt.date(2026, 12, 22)).isoformat() == "2026-12-23T23:00:00+09:00"   # Tuesday: Wednesday
    assert rounds.due(dt.date(2026, 1, 9)).date() == dt.date(2026, 1, 12)                 # Friday: Monday


def test_reference_date_is_the_sunday_of_the_release_week():
    assert rounds.reference(dt.date(2026, 12, 13)) == dt.date(2026, 12, 27)   # published Tuesday, December 22


def test_new_weeks_are_found_and_recorded_once(tmp_path, monkeypatch):
    log = tmp_path / "rounds.csv"
    log.write_text(",".join(rounds.COLUMNS) + "\n")
    out = {WEEK: dt.date(2026, 12, 28)}
    monkeypatch.setattr(rounds, "published", out.get)
    assert rounds.newest(log) == (WEEK, dt.date(2026, 12, 28))
    rounds.record(WEEK, dt.date(2026, 12, 28), log)
    assert rounds.newest(log) is None
    assert rounds.past(log)[0] == {"reference_date": "2027-01-03", "newest_data_week": "2026-12-20", "data_published": "2026-12-28", "due": "2026-12-29T23:00+09:00"}


def test_publication_date_is_read_from_the_page(monkeypatch):
    monkeypatch.setattr(rounds, "fetch", lambda url: "<p>更新 2026.12.28</p>".encode() if url.endswith("html") else b"x")
    assert rounds.published(WEEK) == dt.date(2026, 12, 28)
    assert rounds.address(WEEK, "{}-teiten.csv").endswith("/2026/51/2026-51-teiten.csv")


def test_year_file():
    text = "報告数・定点当り報告数\n2026年02週\nインフルエンザ,,,,,\n,総数,総数,01週,01週,02週,02週\n,報告,定当,報告,定当,報告,定当\n総数,9,3,6,2.0,3,1.0\n東京都,5,-,-,-,\"1,200\",4.5\n"
    t = data.year_file(text.encode("cp932"), 2026)
    assert ("flu", pd.Timestamp("2026-01-10"), "13", 1200.0, 4.5) in t and ("flu", pd.Timestamp("2026-01-03"), "13", 0.0, 0.0) in t and len(t) == 4


def test_rsv_has_no_rate_before_2018():
    text = "報告数・定点当り報告数\n,インフルエンザ,,RSウイルス感染症,\n,報告,定当,報告,\n総数,10,2.0,30,\n"
    t = data.week_file(text.encode("cp932"), 2013, 1)
    assert t[0] == ("flu", pd.Timestamp("2013-01-05"), "JP", 10.0, 2.0) and t[1][3] == 30 and np.isnan(t[1][4])


def test_closed_weekdays():
    got = model.closed_weekdays(pd.DatetimeIndex(["2026-12-19", "2027-01-02", "2027-01-16"]))
    assert list(got) == [0, 4, 1]   # normal week; December 29 to January 1; Coming of Age Day


def test_a_good_file_passes(forecast, tmp_path):
    assert len(forecast) == 3 * 48 * 5 * 23
    assert hub.check_file(save(forecast, tmp_path)) == []
    row = forecast[(forecast.horizon == -1)].iloc[0]
    assert str(row.reference_date) == "2027-01-03" and str(row.target_end_date) == "2026-12-27"


@pytest.mark.parametrize("column, value", [("location", "48"), ("target", "x"), ("value", "-1"), ("value", ""), ("target_end_date", "2027-01-04"), ("output_type_id", "0.5"), ("reference_date", "2027-01-10"), ("horizon", "4")])
def test_bad_files_are_caught(forecast, tmp_path, column, value):
    t = forecast.astype(str)
    t.iloc[0, t.columns.get_loc(column)] = value
    assert hub.check_file(save(t, tmp_path))


def test_wrong_names_are_caught(forecast, tmp_path):
    assert hub.check_file(save(forecast, tmp_path, "2027-01-03-other-model.csv"))
    assert hub.check_file(save(forecast.assign(reference_date="2027-01-04"), tmp_path, "2027-01-04-kawrydav-blend.csv"))


def test_model_follows_the_level_and_orders_quantiles(monkeypatch):
    rng, weeks, places = np.random.default_rng(1), pd.date_range("2023-05-13", "2026-12-19", freq="7D"), ["JP", "01", "02"]
    x = pd.DataFrame(np.exp(1 + np.sin(np.arange(len(weeks)) / 8))[:, None] * rng.uniform(0.9, 1.1, (len(weeks), 3)), weeks, places)
    monkeypatch.setattr(model, "ROUNDS", 20)
    h = {v: model.History(v, x) for v in model.START}
    for q in model.one_step(h, [], np.array([0.1, 0.5, 0.9]), 1).values():
        assert (np.diff(q) >= 0).all() and 0 <= q[1] < 20


def test_adjustments_lower_covid_and_widen_flu():
    levels, values = np.array([0.1, 0.5, 0.9]), np.array([0.0, 2.0, 5.0])
    assert np.array_equal(model.adjust("rsv", 5, values, levels), values)
    flu, near, far = model.adjust("flu", 5, values, levels), model.adjust("covid", 1, values, levels), model.adjust("covid", 5, values, levels)
    assert np.isclose(flu[1], 2) and flu[2] > 5 and flu[0] == 0
    assert far[0] == 0 and (far[1:] < near[1:]).all() and (near[1:] < values[1:]).all()
