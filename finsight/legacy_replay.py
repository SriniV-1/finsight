"""Historical reconstruction only. Deliberately uses revised facts unavailable at forecast time."""
import argparse
from pathlib import Path

import pandas as pd

from finsight import forecast as fc
from finsight import study


def replay(path, end, through, choices, quarters=8, minimum=25):
    facts = study.archive(through, path)
    flow = facts[(facts.metric == "revenue") & facts.start.notna()]
    # The original selector sorted only by concept and filing date. Resolve exact
    # ties by earliest start in this archive, matching the historical SQL input order.
    def pick(rows):
        return rows.sort_values(["priority", "filed", "start"], ascending=[True, False, True]).drop_duplicates(
            ["ticker", "metric", "end"])

    years = pick(flow[(flow.form == "10-K") & flow.days.between(350, 380)])
    raw = fc.metrics.quarterly_flows(pick(flow[flow.days.between(80, 100)]), years)
    raw["quarter"] = pd.PeriodIndex(raw.end, freq="Q")
    # SQLite's historical unordered pivot used its last row per calendar quarter.
    # Resolve only ambiguous periods from the archived reconstruction's end dates.
    periods = pd.read_csv(choices)
    periods["quarter"] = pd.PeriodIndex(periods.quarter, freq="Q")
    ambiguous = raw[raw.duplicated(study.KEY, keep=False)]
    selected = ambiguous.merge(periods, left_on=study.KEY + ["end"],
                               right_on=study.KEY + ["period_end"], validate="one_to_one")
    if (periods.duplicated(study.KEY).any() or len(selected) != len(periods)
            or len(selected) != len(ambiguous.drop_duplicates(study.KEY))):
        raise ValueError("Period choices do not match this archive")
    wide = pd.concat([raw.drop_duplicates(study.KEY, keep=False), selected])
    wide = wide[study.KEY + ["val"]].rename(columns={"val": "revenue"})
    data = fc.features(wide)
    data = data[data.target.notna()]
    rows = []
    for q in pd.period_range(end=end, periods=quarters, freq="Q"):
        train, test = data[data.quarter < q], data[data.quarter == q]
        if len(test) < minimum:
            raise ValueError(f"Not enough historical observations for {q}")
        rows.append(study.predict(train, test, 60, ["seasonal_naive", "growth", "gbm"]))
    return study.errors(pd.concat(rows, ignore_index=True), ["seasonal_naive", "growth", "gbm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--through", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--choices", type=Path, required=True)
    opts = parser.parse_args()
    result = replay(opts.db, opts.end, opts.through, opts.choices)
    result.to_csv(opts.output, index=False, mode="x")
    print("Retrospective only. MAPE (%) on", len(result), "forecasts")
    print(100 * result.filter(regex="^ape_").mean())
