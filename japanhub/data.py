"""Weekly reports per sentinel clinic by prefecture, downloaded from the Japan Institute for Health Security (JIHS).

Source: Infectious Diseases Weekly Report, https://id-info.jihs.go.jp/surveillance/idwr/provisional/ . The files are not kept in this repository.
Inside the code a week is named by its Saturday, which lines it up with the US and European weeks the flu model also learns from.
2018 on: one file per year. 2013 to 2017: one file per week; RSV was published there as the number of reports only, so it is divided by the
number of clinics that reported in 2018.
"""
import csv
import datetime as dt
import io
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .rounds import ROOT, SITE, address, fetch

FOLDER = ROOT / "data" / "jihs"
LOCATIONS = pd.read_csv(ROOT / "auxiliary-data" / "locations.csv", dtype=str, keep_default_na=False)
CODE = dict(zip(LOCATIONS.location_name_ja, LOCATIONS.location))
TARGETS = {"flu": "wk inc flu clinic rate", "covid": "wk inc covid clinic rate", "rsv": "wk inc rsv clinic rate"}
NATION = "JP"


def tidy(s):
    return re.sub(r"\s", "", s)


def number(s):
    s = s.replace(",", "").strip()
    if s == "-":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def rows(raw):
    for encoding in ("utf-8-sig", "cp932"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "報告" in text:
            return list(csv.reader(io.StringIO(text)))
    raise ValueError("not a table of reports")


def virus(name):
    name = tidy(name)
    if "入院" in name:
        return None
    if name.startswith("インフルエンザ"):
        return "flu"
    if "COVID" in name or "コロナ" in name:
        return "covid"
    return "rsv" if name.startswith(("RS", "ＲＳ")) else None


def saturday(year, week):
    return pd.Timestamp(dt.date.fromisocalendar(year, week, 6))


def year_file(raw, year):
    """[(virus, week, place, reports, reports per clinic)]"""
    out, current, weeks = [], None, []
    for r in rows(raw)[2:]:
        name = tidy(r[0]) if r else ""
        if name and not any(c.strip() for c in r[1:]):
            current = virus(name)
        elif any(re.fullmatch(r"\d\d週", tidy(c)) for c in r):
            weeks = [tidy(c) for c in r]
        elif current and name in CODE:
            for j in range(1, len(r) - 1):   # two columns per week: reports, and reports per clinic
                if re.fullmatch(r"\d\d週", weeks[j]) and weeks[j + 1] == weeks[j] != weeks[j - 1]:
                    out.append((current, saturday(year, int(weeks[j][:2])), CODE[name], number(r[j]), number(r[j + 1])))
    return out


def week_file(raw, year, week):
    """The same, for one week from 2013 to 2017."""
    table, out = rows(raw), []
    top = next(i for i, r in enumerate(table) if any(virus(c) for c in r))
    for j, head in enumerate(table[top]):
        if v := virus(head):
            for r in table[top + 1:]:
                if r and tidy(r[0]) in CODE:
                    out.append((v, saturday(year, week), CODE[tidy(r[0])], number(r[j]), np.nan if v == "rsv" else number(r[j + 1])))
    return out


def weeks_in(year):
    return dt.date(year, 12, 28).isocalendar().week


def get(name, addresses, keep=True):
    """From the local copy if there is one, else from the first address that has it."""
    path = FOLDER / name
    if keep and path.exists():
        return path.read_bytes()
    raw = next((x for x in map(fetch, addresses) if x is not None), None)
    if raw is None:
        raise FileNotFoundError(f"{name} not found at JIHS")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def old_address(year, week, name):
    return f"{SITE}niid/images/idwr/sokuho/idwr-{year}/{year}{week:02d}/{year}-{week:02d}-{name}.csv"


def load(sunday, fill=True):
    """{virus: reports per clinic, weeks x places} up to the week ending on this Sunday. fill: a missing number is replaced by the one before."""
    this_year, _, _ = sunday.isocalendar()
    old = [(y, w) for y in range(2013, 2018) for w in range(1, weeks_in(y) + 1)]
    with ThreadPoolExecutor(3) as pool:
        early = list(pool.map(lambda a: get(f"past/{a[0]}-{a[1]:02d}.csv", [old_address(*a, "teiten")]), old))
    out = [x for raw, a in zip(early, old) for x in week_file(raw, *a)]
    for y in range(2018, this_year):
        last = dt.date.fromisocalendar(y, weeks_in(y), 7)
        out += year_file(get(f"past/{y}.csv", [address(last, "{}-teiten-tougai.csv"), old_address(y, weeks_in(y), "teiten-tougai")]), y)
    out += year_file(get("this-year.csv", [address(sunday, "{}-teiten-tougai.csv")], keep=False), this_year)
    t = pd.DataFrame(out, columns=["virus", "week", "place", "n", "rate"])
    tables, last = {}, pd.Timestamp(sunday) - pd.Timedelta(days=1)
    for v, x in t.groupby("virus"):
        n, rate = (x.pivot(index="week", columns="place", values=c).asfreq("7D")[list(LOCATIONS.location)] for c in ("n", "rate"))
        if v == "rsv":
            rate = rate.fillna(n[:"2017"] / (n.loc["2018"].sum() / rate.loc["2018"].sum()))
        rate = rate[rate.first_valid_index():]
        if rate.index[-1] != last or rate.iloc[-1].isna().sum() > 5 or np.isnan(rate[NATION].iloc[-1]):
            raise ValueError(f"{v}: the week ending {sunday} is missing or incomplete")
        for place in rate.columns[rate.iloc[-1].isna()] if fill else ():
            print(f"CHECK: {v} {place} has no number for the newest week; the week before is used")
        tables[v] = rate.ffill(limit=2) if fill else rate
    return tables


def time_series(tables):
    """The same numbers in the layout of the CDC hub's time-series file."""
    names = LOCATIONS.set_index("location").location_name
    out = []
    for v, x in tables.items():
        long = x.rename_axis(index="week", columns="location").stack().rename("observation").reset_index()
        out.append(pd.DataFrame({"target_end_date": (long.week + pd.Timedelta(days=1)).dt.date, "target": TARGETS[v], "location": long.location,
                                 "location_name": long.location.map(names), "observation": long.observation.round(4)}))
    return pd.concat(out)
