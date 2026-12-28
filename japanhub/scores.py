"""The weekly report: how close were the forecasts? Scored like the CDC FluSight hub, on the 47 prefectures (the total for Japan is left out).

Score of one forecast: the weighted interval score (WIS), which grows with the distance from the published number and with the width of the range.
Relative WIS: every pair of models is compared on the numbers both of them forecast; a model's result is the geometric mean of its ratios to all
models, divided by the baseline's. Below 1 is better than the baseline.
Only averages over many prefectures are published, as the published numbers themselves are not stored in this hub.
"""
import datetime as dt

import numpy as np
import pandas as pd

from . import baseline, data, ensemble, hub
from .data import NATION
from .rounds import ROOT, past

TASK = ["reference_date", "target", "horizon", "location"]
LEVELS = np.array(hub.LEVELS)
ENOUGH = 0.5          # a model needs this share of the forecasts to get a score
PREFECTURES = 24      # rows of scores.csv with fewer prefectures are left out
NAMES = {"wk inc flu clinic rate": ("Influenza", "インフルエンザ"), "wk inc covid clinic rate": ("COVID-19", "COVID-19"), "wk inc rsv clinic rate": ("RSV", "RSウイルス感染症")}


def wis(q, y):
    """q: (n, 23 quantiles), y: (n)."""
    d = np.asarray(y, float)[:, None] - q
    return 2 * np.where(d >= 0, LEVELS * d, (LEVELS - 1) * d).mean(1)


def yardstick(sunday):
    """The baseline from the numbers as published for the week ending on this Sunday."""
    return hub.table(baseline.forecast(data.load(sunday), hub.LEVELS), sunday)


def scored(truth, root=ROOT, make=yardstick):
    """One row per model and forecast number whose real value is out. truth: columns target_end_date, target, location, observation."""
    rounds, tables = {r["reference_date"]: dt.date.fromisoformat(r["newest_data_week"]) for r in past(root / "auxiliary-data" / "rounds.csv")}, []
    truth = truth.assign(target_end_date=truth["target_end_date"].astype(str)).dropna(subset=["observation"])
    truth = truth[truth["location"] != NATION][["target_end_date", "target", "location", "observation"]]
    for f in sorted((root / "model-output").glob("*/*.csv")):
        if f.name[:10] in rounds and not hub.check_file(f):
            tables.append((f.parent.name, pd.read_csv(f, dtype={"location": str})))
    ends, out = truth["target_end_date"].max(), []
    for ref in sorted({t["reference_date"].iloc[0] for _, t in tables if t["target_end_date"].min() <= ends}):
        tables.append((baseline.MODEL, make(rounds[ref])))
    for name, t in tables:
        t = t.assign(**{c: t[c].astype(str) for c in ("reference_date", "target_end_date")}, output_type_id=t["output_type_id"].astype(float), value=t["value"].astype(float))
        w = t.pivot(index=[*TASK, "target_end_date"], columns="output_type_id", values="value").reset_index().merge(truth, on=["target_end_date", "target", "location"])
        if w.empty:
            continue
        q, y = w[hub.LEVELS].to_numpy(float), w["observation"].to_numpy(float)
        inside = lambda lo, hi: (y >= q[:, hub.LEVELS.index(lo)] - 1e-9) & (y <= q[:, hub.LEVELS.index(hi)] + 1e-9)
        out.append(w[[*TASK, "target_end_date"]].assign(model=name, wis=wis(q, y), log_wis=wis(np.log1p(q), np.log1p(y)), in50=inside(.25, .75), in95=inside(.025, .975)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[*TASK, "target_end_date", "model", "wis", "log_wis", "in50", "in95"])


def relative(s, column):
    """{model: relative WIS} from the rows of one disease."""
    w = s.pivot(index=TASK, columns="model", values=column)
    theta = {}
    for a in w:
        ratios = []
        for b in w:
            both = w[[a]].notna().to_numpy()[:, 0] & w[[b]].notna().to_numpy()[:, 0]
            if both.any() and w[b][both].mean() > 0 and w[a][both].mean() > 0:
                ratios.append(np.log(w[a][both].mean() / w[b][both].mean()))
        theta[a] = np.exp(np.mean(ratios)) if ratios else np.nan
    return {m: x / theta[baseline.MODEL] for m, x in theta.items()} if baseline.MODEL in theta else dict.fromkeys(theta, np.nan)


def table(s):
    """One line per model, best first; models with too few forecasts come last, without a score."""
    tasks = len(s[TASK].drop_duplicates())
    g = s.groupby("model")
    out = pd.DataFrame({"sent": g.size() / tasks, "in50": g["in50"].mean(), "in95": g["in95"].mean()})
    enough = out.index[out["sent"] >= ENOUGH]
    part = s[s["model"].isin(enough)]
    out["relative"], out["log"] = pd.Series(relative(part, "wis"), dtype=float), pd.Series(relative(part, "log_wis"), dtype=float)
    out.loc[~out.index.isin(enough), ["in50", "in95"]] = np.nan
    return out.sort_values("relative", na_position="last")


def markdown(t, japanese):
    head = ("順位", "モデル", "相対WIS", "相対WIS(対数)", "50%の幅に入った割合", "95%の幅に入った割合", "予測の提出率") if japanese else (
        "Rank", "Model", "Relative WIS", "Relative WIS (log)", "In 50% range", "In 95% range", "Forecasts sent")
    lines, rank, f = ["| " + " | ".join(head) + " |", "|---|---|---|---|---|---|---|"], 0, lambda x, p: "–" if np.isnan(x) else format(x, p)
    for m, r in t.iterrows():
        own = m in (baseline.MODEL, ensemble.MODEL)   # the hub's own forecasts are shown in place but not ranked
        rank += not own and not np.isnan(r["relative"])
        lines.append(f"| {'–' if own or np.isnan(r['relative']) else rank} | {m} | {f(r['relative'], '.2f')} | {f(r['log'], '.2f')} | {f(r['in50'], '.0%')} | {f(r['in95'], '.0%')} | {r['sent']:.0%} |")
    return "\n".join(lines)


def report(s):
    """The report as Markdown, in English and Japanese."""
    newest, n = s["target_end_date"].max(), s["reference_date"].nunique()
    day = dt.date.fromisoformat(newest)
    text = {0: f"""# How good were the forecasts? / 予測の成績

[English](#english) | [日本語](#日本語)

## English

Numbers published up to the week ending **{day}**. Rounds scored so far: {n}.

- **Relative WIS:** the average error compared with the baseline ("the same as now"). Below 1 is better than the baseline; 0.80 means 20% less error. The method is the one the CDC FluSight hub uses: the weighted interval score, with models compared in pairs on the numbers both of them forecast.
- **Log:** the same on a logarithmic scale, where every prefecture counts about equally. Otherwise those with many patients count more.
- **In 50% / 95% range:** how often the published number was inside the range. Ideally 50% and 95%.
- Only the 47 prefectures are scored, not the total for Japan. All forecast weeks count, from -1 to 3.
- A model needs at least half of the forecasts for a score. The baseline and the ensemble are not ranked.
- JIHS may still revise its numbers, so past scores can change a little.
""", 1: f"""
## 日本語

**{day.year}年{day.month}月{day.day}日**に終わる週までの公表値による成績です。これまでに評価した回数: {n}回。

- **相対WIS:** ベースライン(「今と同じ」とする予測)と比べた平均誤差です。1より小さければベースラインより良く、0.80なら誤差が20%小さいことを示します。米国CDCのFluSightハブと同じ方法で、重み付き区間スコア(WIS)を使い、両方のモデルが予測した値だけでモデルを2つずつ比べます。
- **対数:** 対数の尺度で計算した同じ指標です。どの都道府県もほぼ同じ重みになります。対数でない場合は、患者の多い都道府県の影響が大きくなります。
- **50%・95%の幅に入った割合:** 公表値が予測の幅に入った割合です。理想は50%と95%です。
- 評価の対象は47都道府県で、全国の値は含みません。-1週から3週先までのすべての予測を使います。
- 成績を出すには、全体の半分以上の予測が必要です。ベースラインとアンサンブルには順位を付けません。
- JIHSの数値は後日修正されることがあるため、過去の成績も少し変わることがあります。
"""}
    out = ""
    for japanese in (0, 1):
        out += text[japanese]
        for title, part in ((("All rounds", "これまでのすべての回")[japanese], s), ((f"Newest week only (ending {day})", f"最新の週のみ({day.month}月{day.day}日まで)")[japanese], s[s["target_end_date"] == newest])):
            out += f"\n### {title}\n"
            for target, names in NAMES.items():
                x = part[part["target"] == target]
                if len(x):
                    out += f"\n**{names[japanese]}**\n\n{markdown(table(x), japanese)}\n"
    return out


def averages(s):
    """scores.csv: averages over prefectures by model, disease, round and horizon."""
    g = s.groupby(["model", "target", "reference_date", "horizon"]).agg(prefectures=("location", "size"), wis=("wis", "mean"), wis_log=("log_wis", "mean"), in_50=("in50", "mean"), in_95=("in95", "mean")).reset_index()
    return g[g["prefectures"] >= PREFECTURES].round(4)


def run(truth, root=ROOT, make=yardstick):
    """Write reports/YYYY-MM-DD.md (newest week scored), the same as reports/README.md, and reports/scores.csv."""
    s = scored(truth, root, make)
    if s.empty:
        print("Nothing to score yet")
        return None
    folder, text = root / "reports", report(s)
    folder.mkdir(exist_ok=True)
    for name in ("README.md", f"{s['target_end_date'].max()}.md"):
        (folder / name).write_text(text, encoding="utf8", newline="\n")
    averages(s).to_csv(folder / "scores.csv", index=False, lineterminator="\n")
    print(f"Saved the report for the week ending {s['target_end_date'].max()}: {s['model'].nunique()} models, {s['reference_date'].nunique()} rounds")
    return folder / "README.md"
