"""Forecast files in the layout of the CDC FluSight hub (hubverse), and the checks every file must pass."""
import datetime as dt
import json
import re

import jsonschema
import numpy as np
import pandas as pd
import yaml

from .data import LOCATIONS, TARGETS
from .rounds import ROOT, past, reference

MODEL = "kawrydav-blend"
LARGEST = 1000   # reports per clinic in a week; the most ever seen in a prefecture is far lower
DESIGNATED = 2   # models per team in the ensemble, as in the CDC FluSight hub
COLUMNS = ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id", "value"]
LEVELS = [0.01, 0.025, *[round(0.05 * k, 2) for k in range(1, 20)], 0.975, 0.99]


def table(forecasts, sunday):
    """forecasts: {step: {(virus, place): quantiles}}. Horizon -1 is one week after the newest published week."""
    ref, out = reference(sunday), []
    for step, places in forecasts.items():
        for (virus, place), values in places.items():
            for level, value in zip(LEVELS, np.maximum.accumulate(values)):
                out.append((ref, TARGETS[virus], step - 2, sunday + dt.timedelta(days=7 * step), place, "quantile", f"{level:g}", f"{value:.4f}"))
    order = {t: i for i, t in enumerate(TARGETS.values())}
    return pd.DataFrame(out, columns=COLUMNS).sort_values(["target", "location", "horizon"], key=lambda c: c.map(order) if c.name == "target" else c, kind="stable")


def path(ref, model=MODEL, folder=ROOT / "model-output"):
    return folder / model / f"{ref}-{model}.csv"


def check_file(file):
    """[problems] of one forecast file."""
    bad, name = [], re.fullmatch(r"(\d{4}-\d\d-\d\d)-([A-Za-z0-9_]{1,16}-[A-Za-z0-9_]{1,16})\.csv", file.name)
    if not name or name[2] != file.parent.name:
        return ["the name must be model-output/team-model/YYYY-MM-DD-team-model.csv"]
    t = pd.read_csv(file, dtype=str, keep_default_na=False)
    if sorted(t.columns) != sorted(COLUMNS):
        return [f"the columns must be {', '.join(COLUMNS)}"]
    if t.empty:
        return ["there are no forecasts in it"]
    if not (ROOT / "model-metadata" / f"{name[2]}.yml").exists():
        bad.append(f"model-metadata/{name[2]}.yml is missing")
    task = json.loads((ROOT / "hub-config" / "tasks.json").read_text(encoding="utf8"))["rounds"][0]["model_tasks"][0]
    if name[1] not in task["task_ids"]["reference_date"]["optional"]:
        bad.append(f"{name[1]} is not a round")
    if not (t.reference_date == name[1]).all():
        bad.append("reference_date must be the date in the file name")
    for column, allowed in (("target", TARGETS.values()), ("location", LOCATIONS.location), ("horizon", ["-1", "0", "1", "2", "3"]), ("output_type", ["quantile"])):
        if wrong := set(t[column]) - set(allowed):
            bad.append(f"unknown {column}: {', '.join(sorted(wrong)[:5])}")
    if bad:
        return bad
    if not (pd.to_datetime(t.target_end_date) == pd.to_datetime(t.reference_date) + pd.to_timedelta(7 * t.horizon.astype(int), unit="D")).all():
        bad.append("target_end_date must be reference_date plus 7 days per horizon")
    t["level"], t["number"] = pd.to_numeric(t.output_type_id, errors="coerce"), pd.to_numeric(t.value, errors="coerce")
    if not (np.isfinite(t.number) & (t.number >= 0) & (t.number <= LARGEST)).all():
        bad.append(f"every value must be a number from 0 to {LARGEST}")
    for key, g in t.sort_values("level").groupby(["target", "location", "horizon"]):
        if len(g) != len(LEVELS) or not np.allclose(g.level, LEVELS):
            bad.append(f"{' | '.join(key)}: needs each of the {len(LEVELS)} quantiles once")
        elif (np.diff(g.number) < 0).any():
            bad.append(f"{' | '.join(key)}: a higher quantile has a lower value")
    return bad


def check_all():
    """{file: [problems]} for everything in the hub."""
    designated = {}
    out, schema = {}, json.loads((ROOT / "hub-config" / "model-metadata-schema.json").read_text(encoding="utf8"))
    for f in sorted((ROOT / "model-metadata").glob("*.yml")):
        meta = yaml.safe_load(f.read_text(encoding="utf8"))
        out[f.name] = [e.message[:300] for e in jsonschema.Draft202012Validator(schema).iter_errors(meta)]
        if not out[f.name] and f"{meta['team_abbr']}-{meta['model_abbr']}" != f.stem:
            out[f.name] = ["the name must be team_abbr-model_abbr.yml"]
        if not out[f.name] and meta["designated_model"]:
            mine = designated.setdefault(meta["team_abbr"], [])
            mine.append(f.stem)
            if len(mine) > DESIGNATED:
                out[f.name] = [f"at most {DESIGNATED} models per team can be designated for the ensemble, and {', '.join(mine[:-1])} already are"]
    for f in sorted(p for p in (ROOT / "model-output").glob("*/*") if p.suffix != ".md"):
        out[f.name] = check_file(f)
    return out


def sent(model=MODEL):
    return [r for r in past() if path(r["reference_date"], model).exists()]
