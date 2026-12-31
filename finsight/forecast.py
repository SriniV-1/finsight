"""In-quarter revenue forecasts: gradient boosting vs a seasonal-naive baseline, walk-forward.

python -m finsight.forecast            # walk-forward MAPE over the last 8 quarters
python -m finsight.forecast NVDA       # also explain the latest forecast for one company

Segment revenue is not in SEC's company-facts API, so this forecasts total company revenue.
"""
import argparse
import sqlite3
import sys
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from finsight import metrics
from finsight.ingest import DB

TEST_QUARTERS = 8
MIN_FIRMS = 25
FEATURES = {
    "yoy_1": "year-over-year growth last quarter",
    "yoy_2": "year-over-year growth two quarters ago",
    "qoq_1": "quarter-over-quarter growth last quarter",
    "seasonal": "last year's jump from the prior quarter into this one",
    "sector_yoy_1": "median year-over-year growth across reporting firms last quarter",
    "inventory_yoy_1": "year-over-year inventory growth last quarter",
}


def load(db_path=DB):
    """Keep every filing vintage. The latest-only quarterly table cannot reconstruct history."""
    if str(db_path).endswith(".csv.gz"):
        from finsight.snapshot import read
        return read(db_path)
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        facts = metrics.load(db, {"revenue", "inventory"})
    facts["filed"] = pd.to_datetime(facts.filed, format="%Y-%m-%d", errors="coerce")
    return facts[facts.filed >= pd.to_datetime(facts.end)].copy()


def cutoff(quarter, day=60):
    """End of filing day, New York time. Day 0 is the close before the quarter."""
    if day not in (0, 30, 60):
        raise ValueError("Use day 0, 30 or 60")
    return (quarter.start_time + pd.Timedelta(days=day - 1, hours=23, minutes=59, seconds=59)).tz_localize(
        "America/New_York")


def snapshot(facts, as_of):
    local_time = as_of.tz_convert("America/New_York").tz_localize(None)
    visible = facts[facts.filed <= local_time]
    flows = visible[(visible.metric == "revenue") & visible.start.notna()]
    years = metrics.pick(flows[(flows.form == "10-K") & flows.days.between(350, 380)])
    rev = metrics.quarterly_flows(flows, years)
    inventory = metrics.pick(visible[(visible.metric == "inventory") & visible.start.isna()])
    q = pd.concat([rev, inventory[["ticker", "metric", "end", "val"]]], ignore_index=True)
    q["quarter"] = pd.PeriodIndex(pd.to_datetime(q.end), freq="Q")
    q = q.sort_values("end").drop_duplicates(["ticker", "quarter", "metric"], keep="last")
    return q.pivot(index=["ticker", "quarter"], columns="metric", values="val").reset_index()


def features(wide, lag=1):
    """Lag 2 backs off one quarter at early origins when last quarter has yet to file."""
    if lag not in (1, 2):
        raise ValueError("Use a one- or two-quarter lag")
    rows = []
    for t, g in wide.groupby("ticker"):
        g = g.set_index("quarter").sort_index()
        # Include pending quarters even without entries in the source table.
        g = g.reindex(pd.period_range(g.index.min(), g.index.max() + lag, freq="Q"))
        r = np.log(g["revenue"].where(g["revenue"] > 0))
        inv = np.log(g["inventory"].where(g["inventory"] > 0)) if "inventory" in g else r * np.nan
        f = pd.DataFrame({
            "ticker": t,
            "revenue": g["revenue"],
            "base": g["revenue"].shift(4),                 # seasonal-naive forecast
            "target": r - r.shift(4),                       # log yoy growth of this quarter
            "yoy_1": (r - r.shift(4)).shift(lag),
            "yoy_2": (r - r.shift(4)).shift(lag + 1),
            "qoq_1": (r - r.shift(1)).shift(lag),
            "seasonal": r.shift(4) - r.shift(5),
            "inventory_yoy_1": (inv - inv.shift(4)).shift(lag),
        }, index=g.index)
        rows.append(f)
    df = pd.concat(rows).rename_axis("quarter").reset_index()
    sector = df.groupby("quarter")["target"].median()
    df["sector_yoy_1"] = (df.quarter - lag).map(sector)
    df["inventory_yoy_1"] = df["inventory_yoy_1"].fillna(0)  # a few firms carry no inventory
    return df[df.base > 0].dropna(subset=["base", "yoy_1", "yoy_2", "qoq_1", "seasonal", "sector_yoy_1"])


def model():
    return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                     loss="huber", random_state=0)


def panel(facts, through=None):
    """Freeze inputs at each origin and labels at the following origin, before any later revisions."""
    if facts.empty:
        raise ValueError("No dated facts. Run finsight.ingest first.")
    # Only complete filing days count. The optional date is inclusive.
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    last_day = today - pd.Timedelta(days=1)
    if through is not None:
        last_day = min(last_day, pd.Timestamp(through).normalize())
    first = pd.Period(facts.end.min(), freq="Q") + 6
    rows = []
    pending = None
    last_origin = last_day.to_period("Q")
    if cutoff(last_origin).date() > last_day.date():
        last_origin -= 1
    for q in pd.period_range(first, last_origin, freq="Q"):
        as_of = cutoff(q)
        wide = snapshot(facts, as_of)
        if "revenue" not in wide:
            continue
        # Assign the previous cohort's outcomes independently of its original inputs.
        if pending is not None:
            actual = wide[wide.quarter == q - 1].set_index("ticker").revenue
            pending["revenue"] = pending.ticker.map(actual.where(actual > 0))
            pending["target"] = np.log(pending.revenue / pending.base)
        frozen = features(wide)
        # Exclude companies whose target was already reported on the forecast date.
        pending = frozen[(frozen.quarter == q) & frozen.revenue.isna()].copy()
        pending["as_of"] = as_of
        pending["label_as_of"] = cutoff(q + 1)
        if not pending.empty:
            rows.append(pending)
    if not rows:
        raise ValueError("No eligible forecasts. Check filing dates and history length.")
    df = pd.concat(rows, ignore_index=True)
    df.attrs["last_origin"] = last_origin
    return df


def training_mask(df, q):
    return (df.quarter < q) & (df.label_as_of <= cutoff(q)) & df.target.notna()


def fit_at(df, q):
    train = df[training_mask(df, q)]
    if train.empty:
        raise ValueError(f"No published training labels before {q}")
    return model().fit(train[list(FEATURES)], train.target), train


def window_audit(df, n_test=TEST_QUARTERS, min_firms=MIN_FIRMS, end=None):
    """Count each firm once before fitting. A fixed window never substitutes earlier quarters."""
    if n_test < 1 or min_firms < 1:
        raise ValueError("Window length and minimum firms must be positive")
    if df.duplicated(["ticker", "quarter"]).any():
        raise ValueError("Duplicate ticker and quarter in forecast panel")
    if end is None:
        quarters = pd.period_range(df.quarter.min(), df.attrs.get("last_origin", df.quarter.max()), freq="Q")
    else:
        quarters = pd.period_range(end=end, periods=n_test, freq="Q")
    counts = df.groupby("quarter").target.agg(eligible="size", paired="count")
    audit = counts.reindex(quarters, fill_value=0).rename_axis("quarter")
    audit["as_of"] = [cutoff(q) for q in quarters]
    audit["label_as_of"] = [cutoff(q + 1) for q in quarters]
    audit["min_firms"] = min_firms
    audit["missing_outcomes"] = audit.eligible - audit.paired
    audit["training_rows"] = [training_mask(df, q).sum() for q in quarters]
    audit["status"] = np.select(
        [audit.eligible == 0, audit.paired == 0, audit.paired < min_firms, audit.training_rows == 0],
        ["no eligible firms", "no outcomes", "thin", "no training labels"], default="ready")
    return audit


def walk_forward(df, n_test=TEST_QUARTERS, min_firms=MIN_FIRMS, end=None, audit_csv=None):
    """Score all methods on the same paired firms, only when the entire window is ready."""
    audit = window_audit(df, n_test, min_firms, end)
    test_qs = audit.index[audit.status == "ready"][-n_test:]
    if audit_csv:
        audit.assign(selected=(len(test_qs) == n_test) & audit.index.isin(test_qs)).to_csv(audit_csv)
    if len(test_qs) != n_test:
        raise ValueError(f"Only {len(test_qs)}/{n_test} quarters ready with at least {min_firms} paired firms.\n"
                         + audit[["eligible", "paired", "status"]].to_string())
    scored = df[df.target.notna()]
    out = []
    for q in test_qs:
        test = scored[scored.quarter == q]
        m, _ = fit_at(df, q)
        pred = test.base * np.exp(m.predict(test[list(FEATURES)]))
        out.append(test.assign(gbm=pred))
    res = pd.concat(out)
    ape = lambda p: (p - res.revenue).abs() / res.revenue
    res["drift"] = res.base * np.exp(res.yoy_1)
    res["ape_gbm"], res["ape_naive"], res["ape_drift"] = ape(res.gbm), ape(res.base), ape(res.drift)
    return res


def explain(df, ticker):
    """Explain only the most recent scheduled origin, never an old missing target."""
    q = df.attrs.get("last_origin", df.quarter.max())
    row = df[(df.ticker == ticker) & (df.quarter == q) & df.target.isna()]
    if row.empty:
        return f"No pending forecast for {ticker} at the {q} cutoff."
    m, train = fit_at(df, q)
    pred = float(m.predict(row[list(FEATURES)])[0])
    lines = [f"As of {cutoff(q).isoformat()}, {ticker} revenue for {row.quarter.iloc[0]} is forecast at ${float(row.base.iloc[0] * np.exp(pred)) / 1e9:.2f}B, "
             f"{100 * (np.exp(pred) - 1):+.1f}% versus the same quarter last year."]
    med = train[list(FEATURES)].median()
    effects = []
    for f, label in FEATURES.items():
        alt = row[list(FEATURES)].copy()
        alt[f] = med[f]
        # Model outputs log growth. Convert both predictions before taking a point difference.
        effects.append((np.exp(pred) - np.exp(float(m.predict(alt)[0])), f, label))
    for d, f, label in sorted(effects, key=lambda e: -abs(e[0]))[:3]:
        val = 100 * (np.exp(float(row[f].iloc[0])) - 1)
        typical = 100 * (np.exp(med[f]) - 1)
        lines.append(f"- {label.capitalize()} was {val:+.1f}% (typical {typical:+.1f}%). "
                     f"Using the typical value would change forecast growth by {-100 * d:+.1f} percentage points.")
    return "\n".join(lines)


def main(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*")
    parser.add_argument("--end", help="last target quarter in a fixed eight-quarter window, e.g. 2026Q3")
    parser.add_argument("--csv", help="save paired predictions, cutoffs, features and errors")
    parser.add_argument("--audit-csv", help="save quarterly coverage before enforcing the window")
    opts = parser.parse_args(args)
    if opts.csv and opts.csv == opts.audit_csv:
        parser.error("Use separate files for predictions and coverage")
    try:
        df = panel(load())
        res = walk_forward(df, end=opts.end, audit_csv=opts.audit_csv)
    except ValueError as error:
        parser.error(str(error))
    if opts.csv:
        res.to_csv(opts.csv, index=False)
    gbm, naive = res.ape_gbm.mean(), res.ape_naive.mean()
    print(f"walk-forward over {res.quarter.nunique()} quarters ({res.quarter.min()}..{res.quarter.max()}), "
          f"{len(res)} forecasts, {res.ticker.nunique()} firms")
    print(f"MAPE gradient boosting {gbm:.1%} | seasonal-naive {naive:.1%} | improvement {1 - gbm / naive:.1%}")
    print(f"median APE gradient boosting {res.ape_gbm.median():.1%} | seasonal-naive {res.ape_naive.median():.1%}")
    print(f"tougher baseline (last year's quarter x last quarter's yoy growth): MAPE {res.ape_drift.mean():.1%}, "
          f"gradient boosting improvement {1 - gbm / res.ape_drift.mean():.1%}")
    print(f"Difference from the historical 7.7% MAPE: {100 * gbm - 7.7:+.2f} percentage points "
          "(descriptive only, eligibility and data vintages can differ).")
    for t in opts.tickers:
        print("\n" + explain(df, t.upper()))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
