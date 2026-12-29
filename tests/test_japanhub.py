import base64
import datetime as dt
import shutil

import numpy as np
import pandas as pd
import pytest

from japanhub import baseline, data, ensemble, hub, model, network, pulls, rounds, scores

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


def three_viruses():
    rng, weeks = np.random.default_rng(2), pd.date_range("2023-05-13", "2026-12-19", freq="7D")
    wave = np.exp(1 + np.sin(np.arange(len(weeks)) / 8))[:, None]
    return {v: model.History(v, pd.DataFrame(wave * rng.uniform(0.9, 1.1, (len(weeks), 3)), weeks, ["JP", "01", "02"])) for v in model.START}


def test_network_forecasts_are_ordered_and_repeatable():
    pytest.importorskip("torch")
    h, abroad = three_viruses(), [model.History(v, x, total) for v, x, total in network.lab_tests(pd.Timestamp("2026-12-12"))]
    assert [len(x.reports.columns) for x in abroad] == [11, 23, 11] and all((x.reports.index.day_of_week == 5).all() for x in abroad)
    make = lambda: network.Network(seeds=1, passes_all=1, passes_own=1).train(h, abroad).forecast(h["rsv"], "01", hub.LEVELS)
    one, two = make(), make()
    assert set(one) == set(model.STEPS)
    for step, q in one.items():
        assert len(q) == 23 and (np.diff(q) >= 0).all() and 0 <= q[11] < 30 and np.array_equal(q, two[step])


class Sevens:
    def __init__(self, **k): pass
    def train(self, *a): return self
    def forecast(self, h, place, levels): return {k: np.full(len(levels), 7.0) for k in model.STEPS}


def test_the_network_changes_only_rsv_in_the_prefectures(monkeypatch, capsys):
    h, levels = three_viruses(), np.array([0.1, 0.5, 0.9])
    trees = {k: {(v, p): np.full(3, 3.0) for v in h for p in ("JP", "01", "02")} for k in model.STEPS}
    monkeypatch.setattr(network, "Network", Sevens)
    for places in model.with_network(trees, h, [], levels).values():
        assert {key for key, q in places.items() if (q == 5).all()} == {("rsv", "01"), ("rsv", "02")}
        assert sum((q == 3).all() for q in places.values()) == 7
    def missing(self, *a): raise network.Unavailable("PyTorch is not installed")
    monkeypatch.setattr(Sevens, "train", missing)
    assert model.with_network(trees, h, [], levels) is trees and "without the neural network" in capsys.readouterr().out


def test_adjustments_lower_covid_and_widen_flu():
    levels, values = np.array([0.1, 0.5, 0.9]), np.array([0.0, 2.0, 5.0])
    assert np.array_equal(model.adjust("rsv", 5, values, levels), values)
    flu, near, far = model.adjust("flu", 5, values, levels), model.adjust("covid", 1, values, levels), model.adjust("covid", 5, values, levels)
    assert np.isclose(flu[1], 2) and flu[2] > 5 and flu[0] == 0
    assert far[0] == 0 and (far[1:] < near[1:]).all() and (near[1:] < values[1:]).all()


@pytest.fixture
def small_hub(tmp_path, monkeypatch, forecast):
    """Three teams: a and b designated, c not; b forecasts only flu."""
    (tmp_path / "auxiliary-data").mkdir()
    (tmp_path / "auxiliary-data" / "rounds.csv").write_text(",".join(rounds.COLUMNS) + "\n2027-01-03,2026-12-20,2026-12-28,2026-12-29T23:00+09:00\n")
    (tmp_path / "model-metadata").mkdir()
    monkeypatch.setattr(hub, "check_file", lambda f: [])
    for team, factor, designated in (("a", 1, True), ("b", 3, True), ("c", 100, False)):
        t = forecast.assign(value=[f"{float(v) * factor:.4f}" for v in forecast.value])
        file = hub.path("2027-01-03", f"{team}-x", tmp_path / "model-output")
        file.parent.mkdir(parents=True)
        (t[t.target == "wk inc flu clinic rate"] if team == "b" else t).to_csv(file, index=False)
        (tmp_path / "model-metadata" / f"{team}-x.yml").write_text(f"designated_model: {str(designated).lower()}\n")
    return tmp_path


def at(day, hour):
    return dt.datetime(2026, 12, day, hour, 11, tzinfo=rounds.JAPAN)


def test_ensemble_is_the_median_where_two_teams_forecast(small_hub, forecast):
    file = ensemble.run(at(30, 12), small_hub)
    t, flu = pd.read_csv(file, dtype={"location": str}), forecast[forecast.target == "wk inc flu clinic rate"]
    assert set(t.target) == {"wk inc flu clinic rate"} and len(t) == len(flu) and list(t.columns) == hub.COLUMNS
    both = t.merge(flu.assign(reference_date=flu.reference_date.astype(str), target_end_date=flu.target_end_date.astype(str), output_type_id=flu.output_type_id.astype(float), value=flu.value.astype(float)),
                   on=ensemble.KEYS, suffixes=("", "_a"))
    assert len(both) == len(t) and np.allclose(both.value, 2 * both.value_a, atol=1e-3)   # halfway between 1 and 3 times
    file.write_text("kept")
    assert ensemble.run(at(30, 13), small_hub) is None and file.read_text() == "kept"      # made once, never changed


def test_ensemble_waits_for_noon_and_for_a_second_team(small_hub):
    assert ensemble.run(at(29, 23), small_hub) is None and ensemble.run(at(30, 11), small_hub) is None
    assert ensemble.run(at(30, 12) + dt.timedelta(days=4), small_hub) is None
    hub.path("2027-01-03", "b-x", small_hub / "model-output").unlink()
    assert ensemble.run(at(30, 12), small_hub) is None and not (small_hub / "model-output" / ensemble.MODEL).exists()


def test_ensemble_of_three_is_the_middle_one(forecast):
    three = {f"{team}-x": forecast.assign(value=v) for team, v in (("a", "1"), ("b", "2"), ("c", "50"))}
    out = ensemble.combine(three)
    assert (out.value == "2.0000").all() and len(out) == len(forecast)
    assert list(out.output_type_id[:23]) == [f"{x:g}" for x in hub.LEVELS]
    assert ensemble.combine({"a-x": forecast, "a-y": forecast}) is None   # two models of one team are not enough


def test_a_team_can_designate_two_models(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "ROOT", tmp_path)
    for folder in ("hub-config", "model-metadata"):
        (tmp_path / folder).mkdir()
    schema = rounds.ROOT / "hub-config" / "model-metadata-schema.json"
    (tmp_path / "hub-config" / schema.name).write_text(schema.read_text(encoding="utf8"), encoding="utf8")
    mine = (rounds.ROOT / "model-metadata" / "kawrydav-blend.yml").read_text(encoding="utf8")
    for name in ("blend", "c2", "c3"):
        (tmp_path / "model-metadata" / f"kawrydav-{name}.yml").write_text(mine.replace('model_abbr: "blend"', f'model_abbr: "{name}"'), encoding="utf8")
    assert [bool(b) for b in hub.check_all().values()] == [False, False, True]
    third = tmp_path / "model-metadata" / "kawrydav-c3.yml"
    third.write_text(third.read_text(encoding="utf8").replace("designated_model: true", "designated_model: false"), encoding="utf8")
    assert not any(hub.check_all().values())


def test_baseline_is_the_newest_number_with_a_growing_range():
    weeks = pd.date_range("2023-05-13", "2026-12-19", freq="7D")
    x = pd.DataFrame({p: np.exp(np.random.default_rng(1).normal(0, .1, len(weeks)).cumsum()) for p in ("JP", "01")}, weeks)
    out = baseline.forecast({"covid": x, "flu": x}, np.array(hub.LEVELS))
    q1, q5 = out[1]["covid", "01"], out[5]["covid", "01"]
    assert np.isclose(q1[11], x["01"].iloc[-1]) and np.isclose(q5[11], x["01"].iloc[-1])
    assert (np.diff(q1) >= 0).all() and q5[-1] - q5[0] > q1[-1] - q1[0]


def test_wis_by_hand():
    assert np.isclose(scores.wis(np.full((1, 23), 2.0), [5.0])[0], 3)          # a single number: the distance
    assert scores.wis(np.full((1, 23), 5.0), [5.0])[0] == 0


@pytest.fixture
def scored_hub(small_hub, forecast):
    """The baseline forecasts everything; a-x misses by half as much, b-x only flu, c-x by far more. The truth is 2 everywhere."""
    for f in (small_hub / "model-output").glob("*/*"):
        f.unlink()
    for model_name, middle, only in (("a-x", 3, None), ("b-x", 3, "wk inc flu clinic rate"), ("c-x", 10, None)):
        file = hub.path("2027-01-03", model_name, small_hub / "model-output")
        file.parent.mkdir(exist_ok=True)
        t = forecast.assign(value=str(middle))
        t.loc[t.location == "JP", "value"] = "999"                             # must not matter
        (t[t.target == only] if only else t).to_csv(file, index=False)
    make = lambda week: forecast.assign(value=[999 if p == "JP" else 4 for p in forecast.location])
    ends = sorted({str(d) for d in forecast.target_end_date})[:2]              # two of the five weeks are published
    truth = pd.DataFrame([(d, t, p, 2.0) for d in ends for t in data.TARGETS.values() for p in data.LOCATIONS.location], columns=["target_end_date", "target", "location", "observation"])
    return small_hub, truth, make


def test_report_ranks_by_relative_wis_on_the_prefectures_only(scored_hub):
    root, truth, make = scored_hub
    s = scores.scored(truth, root, make)
    assert "JP" not in set(s.location) and s.location.nunique() == 47 and s.target_end_date.nunique() == 2
    flu = scores.table(s[s.target == "wk inc flu clinic rate"])
    assert flu.relative.round(6).to_dict() == {"a-x": .5, "b-x": .5, baseline.MODEL: 1., "c-x": 4.}
    assert not (root / "model-output" / baseline.MODEL).exists()               # it holds published numbers
    text = scores.run(truth, root, make).read_text(encoding="utf8")
    assert "| 1 | a-x | 0.50 |" in text and f"| – | {baseline.MODEL} | 1.00 |" in text and "インフルエンザ" in text
    assert (root / "reports" / "2027-01-03.md").exists()
    csv = pd.read_csv(root / "reports" / "scores.csv")
    assert (csv.prefectures == 47).all() and "observation" not in csv


def test_report_gives_no_score_for_a_few_forecasts(scored_hub):
    root, truth, make = scored_hub
    f = hub.path("2027-01-03", "a-x", root / "model-output")
    t = pd.read_csv(f, dtype=str)
    t[t.location == "13"].to_csv(f, index=False)                               # one prefecture: its number could be worked out from the score
    s = scores.scored(truth, root, make)
    assert np.isnan(scores.table(s[s.target == "wk inc flu clinic rate"]).loc["a-x", "relative"]) and "a-x" not in set(scores.averages(s).model)


class FakeGitHub:
    def __init__(self, files, author="me"):
        self.blobs, self.calls, self.comments = {str(i): c for i, (_, _, c) in enumerate(files)}, [], []
        self.files = [{"filename": n, "status": s, "sha": str(i)} for i, (n, s, _) in enumerate(files)]
        self.pull = {"number": 7, "state": "open", "draft": False, "base": {"ref": "main"}, "head": {"sha": "abc"}, "user": {"login": author}}

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        if "/files" in path:
            return self.files
        if "/blobs/" in path:
            return {"content": base64.b64encode(self.blobs[path.split("/")[-1]]).decode()}
        if "/comments" in path:
            if method == "GET":
                return self.comments
            if method == "POST":
                self.comments.append({"id": 1, "user": {"login": "github-actions[bot]"}, "body": body["body"]})
            else:
                self.comments[0]["body"] = body["body"]
        return self.pull

    merged = property(lambda self: [b for m, p, b in self.calls if p.endswith("/merge")])


@pytest.fixture
def real_hub(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "ROOT", tmp_path)
    for folder in ("hub-config", "model-metadata", "auxiliary-data"):
        shutil.copytree(rounds.ROOT / folder, tmp_path / folder)
    (tmp_path / "auxiliary-data" / "rounds.csv").write_text(",".join(rounds.COLUMNS) + "\n2027-01-03,2026-12-20,2026-12-28,2026-12-29T23:00+09:00\n")
    return tmp_path


OURS = "model-output/kawrydav-blend/2027-01-03-kawrydav-blend.csv"


def pull(real_hub, files, author="kawrydav", when=(29, 22)):
    g = FakeGitHub(files, author)
    return pulls.handle(g, g.pull, at(*when), real_hub), g


def test_a_good_forecast_is_merged_exactly_as_checked(real_hub, forecast):
    result, g = pull(real_hub, [(OURS, "added", forecast.to_csv(index=False).encode())], author="KawryDav")
    assert result == "merged" and g.merged[0]["sha"] == "abc" and not g.comments


def test_other_pull_requests_are_never_merged(real_hub, forecast):
    good, name = forecast.to_csv(index=False).encode(), OURS
    meta = (rounds.ROOT / "model-metadata" / "kawrydav-blend.yml").read_bytes()
    for expected, files, author, when in (
            ("waiting", [(name, "added", good)], "stranger", (29, 22)),                                     # someone else's model
            ("problems", [(name, "added", good)], "kawrydav", (30, 1)),                                     # too late
            ("problems", [(name, "added", good.replace(b"quantile,0.5,", b"quantile,0.51,"))], "kawrydav", (29, 22)),
            ("problems", [(name, "added", b"\xff\x00nonsense")], "kawrydav", (29, 22)),
            ("problems", [(name, "added", b"")], "kawrydav", (29, 22)),
            ("waiting", [(name, "removed", good)], "kawrydav", (29, 22)),
            ("waiting", [(name, "renamed", good)], "kawrydav", (29, 22)),
            ("problems", [(name, "added", good), ("japanhub/hub.py", "modified", b"")], "kawrydav", (29, 22)),
            ("problems", [(name, "added", good), (".github/workflows/x.yml", "added", b"")], "kawrydav", (29, 22)),
            ("waiting", [("model-metadata/kawrydav-blend.yml", "modified", meta)], "kawrydav", (29, 22)),    # who may send is decided by a person
            ("problems", [(name.replace("kawrydav-blend", "new-one"), "added", good)], "stranger", (29, 22)),
            ("problems", [("model-output/../x/2027-01-03-x.csv", "added", good)], "kawrydav", (29, 22))):
        result, g = pull(real_hub, files, author, when)
        assert (result, g.merged, len(g.comments)) == (expected, [], 1), (expected, files[0][:2], author, result)


def test_a_wrong_unit_waits_and_the_comment_is_updated_not_repeated(real_hub, forecast):
    shutil.copy(real_hub / "model-metadata" / "kawrydav-blend.yml", real_hub / "model-metadata" / "other-one.yml")
    ours = hub.path("2027-01-03", hub.MODEL, real_hub / "model-output")
    ours.parent.mkdir(parents=True)
    forecast.to_csv(ours, index=False)
    result, g = pull(real_hub, [(OURS.replace("kawrydav-blend", "other-one"), "added", forecast.assign(value=forecast.value.astype(float) * 100).to_csv(index=False).encode())])
    assert result == "waiting" and "5 times" in g.comments[0]["body"]
    g.blobs["0"] = b"x"
    assert pulls.handle(g, g.pull, at(29, 22), real_hub) == "problems" and len(g.comments) == 1 and "fixing" in g.comments[0]["body"]


def test_a_pull_request_changed_during_the_check_is_not_merged(real_hub, forecast):
    g = FakeGitHub([(OURS, "added", forecast.to_csv(index=False).encode())], "kawrydav")
    before = {**g.pull, "head": {"sha": "older"}}
    assert pulls.handle(g, before, at(29, 22), real_hub) == "skipped" and not g.merged


def test_a_record_of_how_a_forecast_was_made_is_kept(tmp_path, capsys):
    import json
    from japanhub import record
    made, old = tmp_path / "out" / "a" / "new.csv", tmp_path / "out" / "old.csv"
    made.parent.mkdir(parents=True)
    old.write_text("1")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "in.csv").write_text("x")
    try:
        with record.keep(tmp_path / "out", tmp_path / "records", tmp_path / "data", {"share": 0.5}):
            made.write_text("2")
            print(f"CHECK something in {record.ROOT}")
            raise SystemExit(1)   # the record is kept even then, and the job still ends this way
    except SystemExit as e:
        assert e.code == 1
    assert "CHECK something" in capsys.readouterr().out
    assert [f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*.json")] == ["records/a/new.json"]
    kept = json.loads((tmp_path / "records" / "a" / "new.json").read_text(encoding="utf-8"))
    assert kept["settings"] == {"share": 0.5} and kept["printed"] == ["CHECK something in ..."] and set(kept["inputs"]) == {"in.csv"}
    assert kept["forecast_fingerprint"] == record.fingerprint(made) and kept["software"]["numpy"] and kept["code"]["fingerprint"]


def test_trouble_with_the_record_does_not_stop_the_forecast(tmp_path, monkeypatch, capsys):
    from japanhub import record
    monkeypatch.setattr(record, "software", lambda: 1 / 0)
    with record.keep(tmp_path, tmp_path / "records", tmp_path / "none", {}):
        (tmp_path / "new.csv").write_text("2")
    assert (tmp_path / "new.csv").exists() and "CHECK: no record" in capsys.readouterr().out
