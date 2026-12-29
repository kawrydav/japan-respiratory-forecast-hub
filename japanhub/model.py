"""kawrydav-blend: how much will reports per clinic grow from the newest week?

Three quarters: LightGBM quantile trees, one model per quantile. One quarter: LightGBM regression trees with a small correction per place, and a range
from their misses in seasons they did not learn from. One model per number of weeks ahead (1 to 5), for the three viruses together.
Flu also learns from the share of positive tests in US regions and European countries (abroad-flu.csv), which are never forecast.
Then two adjustments measured on past misses: COVID-19 is lowered a little and the flu ranges are widened (adjust).
At the end a neural network (network.py) gets half of the RSV forecast for the prefectures.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import jpholiday
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import network
from .data import NATION
from .rounds import ROOT

STEPS = (1, 2, 3, 4, 5)   # weeks after the newest published week
SHARE = {"quantile": 0.75, "regression": 0.25}
SETTINGS = dict(objective="regression", learning_rate=0.06, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7, bagging_fraction=0.7,
                bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True, num_threads=1, verbose=-1)
ROUNDS, PENALTY, GROUPS, MIN_WEEKS, MIN_ABROAD = 120, 300.0, 3, 30, 70
START = {"flu": "2013-01-05", "covid": "2023-05-13", "rsv": "2013-01-05"}   # COVID-19: since it is reported by sentinel clinics
PANDEMIC = {"flu": ("2020-03-14", "2022-10-01"), "rsv": ("2020-03-14", "2021-02-27")}   # hardly any reports: not learned from

# COVID-19 per clinic has fallen by 40 to 46% a year since 2023, and in tests the forecasts ran too high, more so further ahead. Half of that is
# taken off: about 1, 4, 7, 9 and 12% for 1 to 5 weeks ahead. To be measured again as weeks come in.
COVID_LOWER, COVID_LOWER_PER_WEEK = 0.071, 0.029   # log(factor) three weeks ahead, and its change per week
FLU_WIDER = 1.2   # distance of the flu quantiles from the middle, on the log scale


def closed(day):
    """Most clinics are closed: national holidays, New Year (December 29 to January 3) and Obon (August 13 to 15)."""
    return jpholiday.is_holiday(day) or (day.month, day.day) >= (12, 29) or (day.month, day.day) <= (1, 3) or (day.month == 8 and 13 <= day.day <= 15)


def closed_weekdays(weeks):
    return np.array([sum(closed((w - pd.Timedelta(days=d)).date()) for d in range(1, 6)) for w in weeks], float)


class History:
    """One virus as known when forecasting: weeks (Saturdays) x places."""

    def __init__(self, virus, reports, nation=NATION):
        self.virus, self.reports, self.nation, self.japan, self.done = virus, reports, nation, nation == NATION, {}
        weeks = reports.index
        self.closed = [closed_weekdays(weeks + pd.Timedelta(days=7 * k)) if self.japan else np.zeros(len(weeks)) for k in range(-1, 6)]

    def table(self, place):
        """(log level, clues) with one row per week; unknown clues are nan."""
        if place not in self.done:
            weeks = self.reports.index
            s, nation = np.log1p(self.reports[place]), np.log1p(self.reports[self.nation])
            growth, year = s.diff(), 2 * np.pi * np.asarray(weeks.day_of_year) / 365.25
            usual = s.rolling(52, min_periods=26).mean() if self.virus == "covid" else s.mean()
            columns = [growth, growth.shift(), s - s.rolling(4, min_periods=3).mean(), s - usual, nation.diff(), nation.diff().shift(), s - nation,
                       growth.abs().rolling(20, min_periods=5).mean(), *[f(k * year) for k in (1, 2) for f in (np.sin, np.cos)],
                       np.full(len(weeks), float(not self.japan)), *self.closed]
            X = np.column_stack([np.asarray(c, float) for c in columns])
            if self.virus in PANDEMIC:
                first, last = PANDEMIC[self.virus]
                X[(weeks > first) & (weeks < last)] = np.nan
            self.done[place] = s.to_numpy().copy(), X
        return self.done[place]

    def weights(self):
        month = self.reports.index.month
        return np.where((month >= 9) | (month <= 5) | (self.virus != "flu"), 1.0, 0.1)


def abroad(last):
    """[History] for US regions and European countries, up to this week."""
    t = pd.read_csv(ROOT / "auxiliary-data" / "abroad-flu.csv", parse_dates=["week"], index_col="week")
    t, out = t[t.index <= last], []
    for total in ("US", "EU"):
        x = t[[c for c in t if c.startswith(total)]]
        out.append(History("flu", x.loc[x.first_valid_index():x.last_valid_index()].ffill(limit=3), total))
    return out


def weighted_quantiles(x, w, levels):
    o = np.argsort(x)
    return np.interp(levels, (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum(), x[o])


def ridge(X, y, w, penalty):
    """The first column (the fixed start) is almost unpenalized."""
    P = np.diag([1e-6] + [penalty] * (X.shape[1] - 1))
    return np.linalg.solve((X * w[:, None]).T @ X + P, (X * w[:, None]).T @ y)


def fit(histories, others, levels, step):
    """One number of weeks ahead: (regression trees, {(virus, place): (correction, misses)}, [quantile trees])."""
    rows = {}
    for k, (virus, h) in enumerate(histories.items()):
        for source in [h, *(others if virus == "flu" else [])]:
            for place in source.reports:
                s, X = source.table(place)
                y, X, w = s[step:] - s[:-step], X[:-step], source.weights()[:-step]
                weeks = source.reports.index[:-step]
                ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
                if ok.sum() < (MIN_WEEKS if source is h else MIN_ABROAD):
                    if source is h:
                        raise ValueError(f"{virus} {place}: only {ok.sum()} past weeks to learn from")
                    continue
                rows[virus, place] = X[ok], y[ok], w[ok], np.asarray(weeks.year - (weeks.month < 8))[ok], np.full(ok.sum(), k)
    F = np.concatenate([np.c_[r[0], r[4]] for r in rows.values()])
    y, w, season = (np.concatenate([r[i] for r in rows.values()]) for i in (1, 2, 3))
    grow = lambda use, **extra: lgb.train({**SETTINGS, **extra}, lgb.Dataset(F[use], y[use], weight=w[use]), ROUNDS)
    everything, unseen = np.ones(len(y), bool), np.zeros(len(y))
    for g in range(GROUPS):   # misses are measured in seasons the trees did not learn from
        held = season % GROUPS == g
        if held.any():
            unseen[held] = grow(~held).predict(F[held])
    fixes = {}
    for key, seen in zip(rows, np.split(unseen, np.cumsum([len(r[1]) for r in rows.values()])[:-1])):
        X, yk, wk = rows[key][:3]
        Z, miss = np.c_[np.ones(len(yk)), X], yk - seen
        own = ridge(Z, miss, wk, PENALTY)
        fixes[key] = own, weighted_quantiles(miss - Z @ own, wk, levels)
    return grow(everything), fixes, [grow(everything, objective="quantile", alpha=float(a)) for a in levels]


def apply(fitted, histories, levels):
    """{(virus, place): quantiles of reports per clinic}, from the newest week."""
    trees, fixes, quantile_trees = fitted
    out = {}
    for k, (virus, h) in enumerate(histories.items()):
        for place in h.reports:
            s, X = h.table(place)
            if not (np.isfinite(X[-1]).all() and np.isfinite(s[-1])):
                raise ValueError(f"{virus} {place}: missing data in the newest weeks")
            F = np.r_[X[-1], k][None]
            own, misses = fixes[virus, place]
            growth = {"quantile": np.sort([m.predict(F)[0] for m in quantile_trees]), "regression": trees.predict(F)[0] + np.r_[1.0, X[-1]] @ own + misses}
            out[virus, place] = sum(SHARE[n] * np.maximum(np.expm1(s[-1] + g), 0) for n, g in growth.items())
    return out


def adjust(virus, step, values, levels):
    """The last step, on finished quantiles."""
    if virus == "covid":
        return values * np.exp(-COVID_LOWER - COVID_LOWER_PER_WEEK * (step - 3))
    if virus == "flu":
        q = np.log1p(values)
        middle = np.interp(0.5, levels, q)
        return np.maximum(np.expm1(middle + FLU_WIDER * (q - middle)), 0)
    return values


def one_step(histories, others, levels, step):
    made = apply(fit(histories, others, levels, step), histories, levels)
    return {(virus, place): adjust(virus, step, values, levels) for (virus, place), values in made.items()}


def forecast(tables, levels, workers=4):
    """{step: {(virus, place): quantiles}}"""
    levels = np.asarray(levels, float)
    histories = {v: History(v, tables[v].loc[START[v]:]) for v in START}
    others = abroad(histories["flu"].reports.index[-1])
    with ProcessPoolExecutor(workers) as pool:
        made = dict(zip(STEPS, pool.map(partial(one_step, histories, others, levels), STEPS)))
    return with_network(made, histories, others, levels)


def with_network(made, histories, others, levels):
    """The network's share is mixed in. If it cannot be used, the trees' forecast stays as it is."""
    try:
        more = [History(virus, x, total) for virus, x, total in network.lab_tests(histories["flu"].reports.index[-1])]
        net = network.Network(steps=len(STEPS)).train(histories, others + more)
        out = {step: dict(places) for step, places in made.items()}
        for virus, share in network.SHARE.items():
            for place in histories[virus].reports.columns.drop(NATION):
                for step, values in net.forecast(histories[virus], place, levels).items():
                    out[step][virus, place] = (1 - share) * made[step][virus, place] + share * values
        print("The neural network has its share of", ", ".join(network.SHARE))
        return out
    except Exception as e:
        print(f"::warning::CHECK: the forecast is made without the neural network: {e}")
        return made
