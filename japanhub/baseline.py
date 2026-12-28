"""The hub's yardstick: "the same as now". Not a serious forecast; every other model is compared with it.

Its middle is the published number itself, and those are not stored in this hub. So the baseline is never saved: scores.py makes it again from the
files that were published for each round.

Middle: the newest published number. Range: how much the place's numbers changed over the same number of weeks in the past, on the scale
log(1 + reports per clinic), counting every change once as a rise and once as a fall. The pandemic weeks with hardly any reports are left out.
"""
import numpy as np

from .model import PANDEMIC, START, STEPS

MODEL = "JapanHub-baseline"


def forecast(tables, levels):
    """{step: {(virus, place): quantiles}}"""
    out = {k: {} for k in STEPS}
    for virus, x in tables.items():
        s = np.log1p(x[START[virus]:])
        if virus in PANDEMIC:
            s[PANDEMIC[virus][0]:PANDEMIC[virus][1]] = np.nan
        for step in STEPS:
            for place in s:
                change = (s[place] - s[place].shift(step)).dropna().to_numpy()
                spread = np.quantile(np.r_[change, -change], levels)
                out[step][virus, place] = np.maximum(np.expm1(s[place].iloc[-1] + spread), 0)
    return out
