"""python -m japanhub check | weekly | ensemble | score | pulls | download | validate"""
import argparse
import datetime as dt
import os
import sys

from . import record, rounds

RECORDS = rounds.ROOT / "auxiliary-data" / "records"


def main():
    p = argparse.ArgumentParser(prog="python -m japanhub")
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("check", help="is there new data to forecast from?")
    s.add_parser("weekly", help="make the forecast for newly published data")
    s.add_parser("ensemble", help="combine the teams' forecasts of the round that has just closed")
    s.add_parser("score", help="write the report on how good the forecasts were (reports/)")
    s.add_parser("pulls", help="check open pull requests and merge good forecasts (runs on GitHub)").add_argument("number", nargs="?", type=int)
    s.add_parser("download", help="save the clinic reports to target-data/time-series.csv")
    s.add_parser("validate", help="check all forecast and metadata files")
    a = p.parse_args()

    if a.command == "validate":
        from . import hub
        checked = hub.check_all()
        problems = {f: b for f, b in checked.items() if b}
        for f, b in problems.items():
            print(f"{f}\n  " + "\n  ".join(b[:20]))
        print(f"{len(checked)} files checked, {len(problems)} with problems")
        sys.exit(bool(problems))

    if a.command == "ensemble":
        from . import ensemble
        with record.keep(rounds.ROOT / "model-output", RECORDS, rounds.ROOT / "data", {}):
            ensemble.run()
        return
    if a.command == "pulls":
        from . import pulls
        sys.exit(pulls.run(a.number))
    if a.command == "score":
        from . import data, scores
        scores.run(data.time_series(data.load(rounds.last_week(), fill=False)))
        return

    new = rounds.newest()
    if a.command == "download":
        from . import data
        week = new[0] if new else rounds.last_week()
        out = rounds.ROOT / "target-data" / "time-series.csv"
        data.time_series(data.load(week)).to_csv(out, index=False, lineterminator="\n")
        print(f"Saved reports per clinic up to the week ending {week} to {out}")
        return

    now, go = dt.datetime.now(rounds.JAPAN), False
    if new is None:
        print("No new data yet")
    elif now > rounds.due(new[1]):
        print(f"::warning::The week ending {new[0]} was due {rounds.due(new[1]):%Y-%m-%d %H:%M} Japan time; too late, no forecast is made")
    else:
        print(f"New: the week ending {new[0]}, published {new[1]}, forecast due {rounds.due(new[1]):%Y-%m-%d %H:%M} Japan time")
        go = True
    if a.command == "check":
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"new={str(go).lower()}\n")
        return
    if go:
        from . import data, hub, model, network
        week, day = new
        file = hub.path(rounds.reference(week))
        file.parent.mkdir(parents=True, exist_ok=True)
        with record.keep(file.parent, RECORDS / hub.MODEL, rounds.ROOT / "data", {"network_share": network.SHARE}):
            hub.table(model.forecast(data.load(week), hub.LEVELS), week).to_csv(file, index=False, lineterminator="\n")
            if bad := hub.check_file(file):
                file.unlink()
                sys.exit("The forecast failed the hub's checks:\n" + "\n".join(bad[:20]))
        rounds.record(week, day)
        print(f"Saved {file.relative_to(rounds.ROOT)}")


if __name__ == "__main__":
    main()
