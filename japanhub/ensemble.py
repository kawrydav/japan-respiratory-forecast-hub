"""The hub's combined forecast: for every disease, place, week and quantile, the median of the designated models' forecasts.

Made once per round, from noon Japan time on the day after the deadline, so that forecasts sent in time can still be accepted that morning.
Only designated models count (at most two per team, see hub.py). At least two teams are needed: with one, it would only repeat that team.
"""
import datetime as dt

import pandas as pd
import yaml

from . import hub
from .rounds import JAPAN, ROOT, past

MODEL = "JapanHub-ensemble"
MIN_TEAMS = 2
WAIT = dt.timedelta(hours=13)    # after the 11 PM deadline: noon the next day
UNTIL = dt.timedelta(days=3)     # later, the next week's numbers may already be out
KEYS = ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id"]


def members(root=ROOT):
    """The designated models, without this one and without baselines."""
    out = []
    for f in sorted((root / "model-metadata").glob("*.yml")):
        meta = yaml.safe_load(f.read_text(encoding="utf8"))
        if meta["designated_model"] and not meta.get("baseline_model") and f.stem != MODEL:
            out.append((f.stem, meta.get("designated_targets") or []))
    return out


def combine(tables):
    """The median of the forecast tables, {model: table}, for whatever at least MIN_TEAMS teams cover. None if there is nothing."""
    if len({m.split("-")[0] for m in tables}) < MIN_TEAMS:
        return None
    t = pd.concat([x.assign(team=m.split("-")[0]) for m, x in tables.items()])
    t["value"], t["output_type_id"], t["horizon"] = t["value"].astype(float), t["output_type_id"].astype(float), t["horizon"].astype(int)
    g = t.groupby(KEYS, sort=False).agg(median=("value", "median"), teams=("team", "nunique")).reset_index()
    g = g[g["teams"] >= MIN_TEAMS]
    if g.empty:
        return None
    g["value"] = [f"{x:.4f}" for x in g["median"]]
    order = {x: i for i, x in enumerate(hub.TARGETS.values())}
    g = g.sort_values(["target", "location", "horizon", "output_type_id"], key=lambda c: c.map(order) if c.name == "target" else c)
    g["output_type_id"] = [f"{x:g}" for x in g["output_type_id"]]
    return g[hub.COLUMNS]


def open_round(now, log):
    """The reference date of the round whose ensemble can be made now, or None."""
    for r in reversed(past(log)):
        due = dt.datetime.fromisoformat(r["due"])
        if due + WAIT <= now <= due + UNTIL:
            return r["reference_date"]
    return None


def run(now=None, root=ROOT):
    """Make the ensemble of the round that has just closed, once. Returns the file, or None."""
    ref = open_round(now or dt.datetime.now(JAPAN), root / "auxiliary-data" / "rounds.csv")
    if ref is None:
        print("No round has just closed")
        return None
    file = hub.path(ref, MODEL, root / "model-output")
    if file.exists():
        print(f"{file.name} is already made")
        return None
    tables = {}
    for model, targets in members(root):
        f = hub.path(ref, model, root / "model-output")
        if not f.exists():
            continue
        if bad := hub.check_file(f):
            print(f"::warning::{f.name} is left out: {bad[0]}")
            continue
        t = pd.read_csv(f, dtype=str, keep_default_na=False)[hub.COLUMNS]
        tables[model] = t[t["target"].isin([targets] if isinstance(targets, str) else targets)] if targets else t
    out = combine(tables)
    if out is None:
        print(f"No ensemble for {ref}: it needs forecasts of the same numbers from at least {MIN_TEAMS} teams (now: {', '.join(tables) or 'none'})")
        return None
    file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(file, index=False, lineterminator="\n")
    if bad := hub.check_file(file):
        file.unlink()
        raise ValueError("The ensemble failed the hub's checks: " + "; ".join(bad[:5]))
    print(f"Saved {file.name} from {', '.join(tables)}")
    return file
