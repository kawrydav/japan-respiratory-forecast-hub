"""When a round opens and closes. Only the standard library, so that the frequent check for new data is quick.

A round belongs to one published week of clinic reports. Weeks run from Monday to Sunday and are named by that Sunday here.
reference_date = the Sunday two weeks after the newest published week. Data normally come out on the Tuesday nine days after a week ends,
so this is the Sunday of the week in which forecasts are made.
Due: 11 PM Japan time on the next weekday (Monday to Friday) after the data come out.
"""
import csv
import datetime as dt
import functools
import html
import http.client
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "auxiliary-data" / "rounds.csv"
COLUMNS = ["reference_date", "newest_data_week", "data_published", "due"]
BEFORE = dt.date(2026, 12, 13)   # the last week published before the first round
JAPAN = dt.timezone(dt.timedelta(hours=9))   # no summer time
SITE = "https://id-info.jihs.go.jp/"
WAITS = (5, 20, 60)   # seconds before the second, third and fourth try


@functools.lru_cache(maxsize=None)
def fetch(url, timeout=60):
    """The file, or None if it does not exist. Tries again after short network trouble."""
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as reply:
                return reply.read()
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (404, 410):
                return None
            if wait is None or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403)):
                raise
            print(f"{url}: {e}; trying again in {wait} seconds")
            time.sleep(wait)


def address(sunday, name):
    year, week, _ = sunday.isocalendar()
    return f"{SITE}surveillance/idwr/provisional/{year}/{week:02d}/{name.format(f'{year}-{week:02d}')}"


def published(sunday):
    """The date the week's page says it was updated, or None if the week is not out."""
    if fetch(address(sunday, "{}-teiten.csv")) is None:
        return None
    page = fetch(address(sunday, "index.html"))
    text = re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", " ", (page or b"").decode("utf8", "replace"))))
    found = re.search(r"更新 ?(\d{4})\.(\d{1,2})\.(\d{1,2})", text)
    if not found:
        raise ValueError(f"no publication date on the page of the week ending {sunday}")
    return dt.date(*map(int, found.groups()))


def due(day):
    day += dt.timedelta(days=1)
    while day.weekday() > 4:
        day += dt.timedelta(days=1)
    return dt.datetime.combine(day, dt.time(23), JAPAN)


def reference(sunday):
    return sunday + dt.timedelta(days=14)


def past(log=LOG):
    with open(log, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def last_week(log=LOG):
    """The newest published week at the last round."""
    rounds = past(log)
    return dt.date.fromisoformat(rounds[-1]["newest_data_week"]) if rounds else BEFORE


def newest(log=LOG):
    """(newest published week after the last round, its publication date), or None if nothing new is out."""
    week, found = last_week(log), None
    for _ in range(8):
        week += dt.timedelta(days=7)
        day = published(week)
        if day is None:
            break
        found = week, day
    return found


def record(week, day, log=LOG):
    with open(log, "a", encoding="utf8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow([reference(week), week, day, due(day).isoformat(timespec="minutes")])
