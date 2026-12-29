"""A small neural network, half of the RSV forecast for the prefectures. The trees in model.py have the rest, and all of flu, COVID-19 and Japan as a whole.

It learns from the three viruses together. It sees the trees' clues plus the last seven weeks of the place and of Japan, and predicts all quantiles of the
growth for one to five weeks ahead at once, trained on the interval score of log(1 + reports per clinic). First it learns from Japan and from lab tests in
US regions and European countries, then from Japan alone. The average of 8 networks: each has its own random start and does not see a random 40% of
the half-years, because the prefectures move together and a network otherwise remembers past seasons.

In tests on December 2024 to December 2026 (retrained every 13 weeks) the error for RSV in the prefectures was 0.976 of the trees' in the first
year and 0.962 in the second. For flu and COVID-19 no version was better in both years, and for Japan as a whole there was no gain.

Needs PyTorch. Without it, `Unavailable` is raised and the trees make the whole forecast.
"""
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from .rounds import ROOT

SHARE = {"rsv": 0.5}
BACK, LIMIT, ABROAD = 7, 5.0, 12   # weeks looked back; cut for scaled inputs; position of the clue "a place abroad"
LEVELS = np.array([0.01, 0.025, *np.arange(0.05, 0.951, 0.05), 0.975, 0.99]).round(3)


class Unavailable(ValueError):
    """The network cannot be used now."""


def lags(a):
    """The log level 1 to 7 weeks earlier, minus now."""
    return np.stack([np.r_[np.full(k, np.nan), a[:-k]] - a for k in range(1, BACK + 1)], axis=1)


def see(h, place):
    """(inputs, log level) by week: the trees' clues, a second level (COVID-19: against all weeks; others: the past 52), 7 lags, the value, 7 lags of the country."""
    s, clues = h.table(place)
    z = pd.Series(s)
    level = z - (z.mean() if h.virus == "covid" else z.rolling(52, min_periods=26).mean())
    return np.c_[clues, level, lags(s), s, lags(np.log1p(h.reports[h.nation]).to_numpy(float))], s


def lab_tests(last):
    """[(virus, percent positive by week, name of the total)]: COVID-19 and RSV in US regions, COVID-19 in Europe, up to this week."""
    t = pd.read_csv(ROOT / "auxiliary-data" / "abroad-covid-rsv.csv", parse_dates=["week"], index_col="week")
    out = []
    for virus, total in (("covid", "US"), ("covid", "EU"), ("rsv", "US")):
        x = t[t.virus == virus]
        x = x[[c for c in x if c.startswith(total)]].dropna(how="all")
        out.append((virus, x[:last].asfreq("7D").ffill(limit=3), total))
    return out


@dataclass
class Network:
    steps: int = 5
    seeds: int = 8             # networks averaged
    width: int = 64
    dropout: float = 0.15
    blur: float = 0.2          # random noise added to the inputs in training
    hidden: float = 0.4        # share of half-years each network does not see
    decay: float = 0.01
    rate: float = 0.004
    batch: int = 512
    passes_all: int = 6        # over Japan and places abroad, equally many rows of each
    passes_own: int = 2        # then over Japan only, at a quarter of the learning rate

    def lessons(self, histories, others):
        """Rows to learn from in Japan and abroad. others: [History] abroad, of any of the viruses."""
        own, abroad = [], ([], [])   # abroad: flu; COVID-19 and RSV
        clues = next(iter(histories.values())).table(next(iter(next(iter(histories.values())).reports)))[1].shape[1]
        for h in [*histories.values(), *others]:
            k, home = list(histories).index(h.virus), h.japan
            needed = np.r_[0:clues, clues + 1, clues + 1 + BACK, clues + 2 + BACK] if home else np.r_[0:clues + 2 + 2 * BACK]
            weeks = h.reports.index
            half = np.asarray(weeks.year * 2 + (weeks.month > 6))
            for place in h.reports:
                X, s = see(h, place)
                y = np.stack([np.r_[s[k_:], np.full(k_, np.nan)] - s for k_ in range(1, self.steps + 1)], axis=1)
                ok = np.isfinite(X[:, needed]).all(axis=1) & np.isfinite(y).any(axis=1)
                limit = 9 if home else 3
                rows = X[ok], np.clip(y[ok], -limit, limit), h.weights()[ok], np.full(ok.sum(), k), half[ok]
                (own if home else abroad[h.virus != "flu"]).append(rows)
        return own, abroad

    def train(self, histories, others):
        try:
            import torch
        except ImportError as e:
            raise Unavailable("PyTorch is not installed") from e
        torch.set_num_threads(1)
        self.torch, self.viruses = torch, list(histories)
        join = lambda parts: [np.concatenate(p) for p in zip(*parts)]
        own, abroad = self.lessons(histories, others)
        X, y, w, virus, half = join(own)
        abroad = [(i, join(p)) for i, p in enumerate(abroad) if p]
        self.middle, self.spread = np.nan_to_num(np.nanmean(X, axis=0)), np.nan_to_num(np.nanstd(X, axis=0)) + 1e-6
        self.spread[ABROAD] = 1.0
        self.size = self.tensor(np.nanstd(y, axis=0))
        mine = self.inputs(X, virus, 3), self.tensor(y), self.tensor(w / w.mean())
        theirs = chance = None
        if abroad:
            theirs = torch.cat([self.inputs(p[0], p[3], i) for i, p in abroad]), self.tensor(np.concatenate([p[1] for _, p in abroad]))
            group, chance = np.concatenate([p[3] + 3 * i for i, p in abroad]), np.concatenate([p[2] for _, p in abroad])
            chance = chance / np.bincount(group, chance)[group]   # each virus and source equally often
            chance = chance / chance.sum()
        self.nets = [self.train_one(seed, mine, half, theirs, chance) for seed in range(self.seeds)]
        return self

    def tensor(self, x):
        return self.torch.tensor(np.asarray(x), dtype=self.torch.float32)

    def inputs(self, X, virus, source):
        """Scaled inputs (0 where unknown) and tags for the virus and where a row is from (3: Japan)."""
        scaled = np.clip(np.nan_to_num((X - self.middle) / self.spread), -LIMIT, LIMIT)
        return self.tensor(np.c_[scaled, np.eye(3)[virus], np.eye(4)[np.full(len(X), source)]])

    def train_one(self, seed, mine, half, theirs, chance):
        torch, nn = self.torch, self.torch.nn
        levels = self.tensor(LEVELS)
        halves = np.unique(half)
        seen = halves[np.random.default_rng(1000 + seed).random(len(halves)) >= self.hidden]
        keep = torch.tensor(np.flatnonzero(np.isin(half, seen)))
        own, rng = [x[keep] for x in mine], np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(own[0].shape[1], self.width), nn.SiLU(), nn.Dropout(self.dropout), nn.Linear(self.width, self.width), nn.SiLU(),
                            nn.Dropout(self.dropout), nn.Linear(self.width, self.steps * len(LEVELS)))
        nn.init.zeros_(net[-1].weight)
        with torch.no_grad():   # start from a plain bell curve around "no change"
            net[-1].bias.copy_((self.tensor([NormalDist().inv_cdf(float(q)) for q in LEVELS]) * 0.8).repeat(self.steps))
        for passes, rate, extra in ((self.passes_all, self.rate, len(own[0]) if theirs else 0), (self.passes_own, self.rate / 4, 0)):
            optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=self.decay)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=passes * -(-(len(own[0]) + extra) // self.batch))
            for _ in range(passes):
                X, y, w = own
                if extra:
                    i = torch.tensor(rng.choice(len(chance), extra, p=chance))
                    X, y, w = torch.cat([X, theirs[0][i]]), torch.cat([y, theirs[1][i]]), torch.cat([w, torch.ones(extra)])
                for i in torch.randperm(len(X)).split(self.batch):
                    known = torch.isfinite(y[i])
                    out = net(X[i] + self.blur * torch.randn_like(X[i])).view(-1, self.steps, len(LEVELS)) * self.size[None, :, None]
                    miss = torch.nan_to_num(y[i])[..., None] - out
                    loss = (torch.maximum(levels * miss, (levels - 1) * miss).mean(-1) * known * w[i][:, None]).sum() / known.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
        return net.eval()

    def forecast(self, h, place, levels):
        """{step: quantiles of reports per clinic}, from the newest week of h."""
        X, s = see(h, place)
        x = self.inputs(X[-1:], [self.viruses.index(h.virus)], 3)
        with self.torch.no_grad():
            g = np.mean([n(x).view(self.steps, -1).numpy() for n in self.nets], axis=0) * self.size.numpy()[:, None]
        values = np.maximum(np.expm1(np.sort(g, axis=1) + s[-1]), 0)
        return {k + 1: values[k][[int(np.argmin(abs(LEVELS - q))) for q in levels]] for k in range(self.steps)}
