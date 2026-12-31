"""Record a scheduled forecast and subsequently score its exact, externally pinned bytes."""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

from finsight import forecast as fc
from finsight import study


def now():
    return pd.Timestamp.now(tz="America/New_York")


def freeze(db, folder, day):
    """A freeze is allowed only on the first local calendar day after a scheduled cutoff."""
    created = now()
    through = created.date() - timedelta(days=1)
    q = pd.Period(created.date(), freq="Q")
    if through != fc.cutoff(q, day).date():
        raise ValueError("Freeze only on the day immediately after the scheduled cutoff")
    facts = study.archive(str(through), db)
    frame = study.build(facts, q, day, through)
    train, test = study.partition(frame, q, day)
    if len(test) < fc.MIN_FIRMS or test.revenue.notna().any():
        raise ValueError("Require a full unreported cohort")
    rows = study.predict(train, test, day).drop(columns=["target", "revenue"])
    if now().date() != created.date():
        raise ValueError("Freeze window elapsed")
    folder.mkdir(parents=True, exist_ok=False)
    rows.to_csv(folder / "frozen.csv", index=False)
    return study.manifest(facts, folder, quarter=str(q), day=day, through=str(through),
                          created=created.isoformat(), train=len(train), eligible=len(rows),
                          label_as_of=fc.cutoff(q + 1).isoformat())


def score(db, frozen, expected, folder):
    """Use only filed outcomes. Never refit a historical prediction."""
    path = frozen / "manifest.json"
    if study.digest(path) != expected:
        raise ValueError("Manifest differs from external record")
    record = json.loads(path.read_text())
    csv = frozen / "frozen.csv"
    if study.digest(csv) != record["files"]["frozen.csv"]:
        raise ValueError("Predictions differ from frozen manifest")
    settings = record["settings"]
    q, day = pd.Period(settings["quarter"], freq="Q"), settings["day"]
    label = fc.cutoff(q + 1)
    if label.isoformat() != settings["label_as_of"] or label.date() >= now().date():
        raise ValueError("Outcome cutoff must match the schedule and be complete")
    forecasts = pd.read_csv(csv, dtype={"ticker": str}, keep_default_na=False)
    if (len(forecasts) != settings["eligible"] or forecasts.ticker.duplicated().any()
            or not forecasts.quarter.eq(str(q)).all() or not forecasts.day.eq(day).all()):
        raise ValueError("Inconsistent frozen cohort")
    facts = study.archive(str(label.date()), db)
    wide = fc.snapshot(facts, label)
    y = wide[wide.quarter == q].set_index("ticker").revenue
    forecasts["revenue"] = forecasts.ticker.map(y.where(y > 0))
    rows = study.errors(forecasts, study.METHODS)
    folder.mkdir(parents=True, exist_ok=False)
    rows.to_csv(folder / "outcomes.csv", index=False)
    paired = rows[rows.revenue.notna()]
    if len(paired) < fc.MIN_FIRMS:
        raise ValueError("Insufficient reported outcomes. See outcomes.csv for exclusions.")
    summary = pd.DataFrame(study.comparison(paired, study.METHODS, "growth"))
    summary.to_csv(folder / "summary.csv", index=False)
    study.manifest(facts, folder, frozen_manifest=expected, scored=now().isoformat(),
                   eligible=len(rows), paired=len(paired), outcome_cutoff=label.isoformat())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=fc.DB)
    commands = parser.add_subparsers(dest="cmd", required=True)
    issue = commands.add_parser("freeze")
    issue.add_argument("folder", type=Path)
    issue.add_argument("--day", type=int, choices=study.DAYS, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("frozen", type=Path)
    evaluate.add_argument("digest")
    evaluate.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.cmd == "freeze":
        print("Publish this manifest SHA-256 with the issuance time:", freeze(args.db, args.folder, args.day))
    else:
        print(score(args.db, args.frozen, args.digest, args.folder).to_string(index=False))
