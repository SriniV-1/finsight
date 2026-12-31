"""Fixed-window, point-in-time revenue experiments. No model APIs or network access."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from finsight import forecast as fc

DAYS = (0, 30, 60)
KEY = ["ticker", "quarter"]
METHODS = ["seasonal_naive", "growth", "ridge", "extra_trees", "gbm"]
ARMS = ["asof_inventory", "asof_no_inventory", "late_inventory", "late_no_inventory"]
ESTIMATORS = {"ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
              "extra_trees": lambda: ExtraTreesRegressor(n_estimators=128, min_samples_leaf=4,
                                                         random_state=0, n_jobs=1),
              "gbm": fc.model}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(through, db):
    """Only use completed filing days. A day is inclusive and has no intraday precision."""
    day = pd.Timestamp(through)
    if pd.isna(day) or day.tzinfo or day != day.normalize():
        raise ValueError("Require a date without a time or timezone")
    if day.date() >= pd.Timestamp.now(tz="America/New_York").date():
        raise ValueError("Only completed New York filing dates are eligible")
    facts = fc.load(Path(db).resolve())
    facts = facts[facts.filed <= day].sort_values(list(facts.columns)).reset_index(drop=True)
    if facts.empty:
        raise ValueError("No dated facts available by requested date")
    return facts


def manifest(facts, folder, **settings):
    """Fingerprint the exact forecast input, including revision dates, as well as local code."""
    here = Path(__file__).parent
    data = dict(
        settings=settings, input_rows=len(facts), last_filing=str(facts.filed.max().date()),
        tickers=sorted(facts.ticker.unique().tolist()),
        facts_sha256=hashlib.sha256(facts.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
        versions=dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                      sklearn=sklearn.__version__),
        code={p.name: digest(p) for p in sorted(here.glob("*.py"))},
        files={p.name: digest(p) for p in sorted(folder.glob("*.csv"))},
    )
    path = folder / "manifest.json"
    with path.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
    return digest(path)


def candidates(wide, day):
    """Keep the most recent usable lag per company, never peek at a future filing."""
    lags = [1] if day == 60 else [1, 2]
    return pd.concat([fc.features(wide, lag).assign(lag=lag) for lag in lags], ignore_index=True)


def build(facts, end, day, through):
    """Freeze features at each origin and outcomes at day 60 of the following quarter."""
    first = pd.Period(facts.end.min(), freq="Q") + 6
    rows = []
    for q in pd.period_range(first, end, freq="Q"):
        origin, label = fc.cutoff(q, day), fc.cutoff(q + 1)
        if origin.date() > through:
            break
        wide = fc.snapshot(facts, origin)
        if "revenue" not in wide:
            continue
        frame = candidates(wide, day)
        pending = frame[(frame.quarter == q) & frame.revenue.isna()].drop_duplicates("ticker").copy()
        if pending.empty:
            continue
        if label.date() <= through:
            outcomes = fc.snapshot(facts, label)
            y = outcomes[outcomes.quarter == q].set_index("ticker").revenue
            pending["revenue"] = pending.ticker.map(y.where(y > 0))
        pending["target"] = np.log(pending.revenue / pending.base)
        rows.append(pending.assign(as_of=origin, label_as_of=label, day=day))
    if not rows:
        raise ValueError(f"Day {day}: no eligible firms by cutoff")
    return pd.concat(rows, ignore_index=True)


def partition(df, q, day):
    train = df[(df.quarter < q) & (df.label_as_of <= fc.cutoff(q, day)) & df.target.notna()]
    return train, df[df.quarter == q]


def predict(train, test, day, methods=METHODS):
    if train.empty or test.empty:
        raise ValueError("Need training rows and eligible forecasts")
    cols = list(fc.FEATURES) + (["lag"] if day != 60 else [])
    out = test.copy()
    for name in methods:
        if name == "seasonal_naive":
            pred = test.base
        elif name == "growth":
            pred = test.base * np.exp(test.yoy_1)
        else:
            estimator = ESTIMATORS[name]().fit(train[cols], train.target)
            pred = test.base * np.exp(estimator.predict(test[cols]))
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise ValueError(f"Invalid prediction from {name}")
        out[name] = pred
    return out


def paired_arms(df, latest):
    """Fix the matched rows, reporting lag and outcome vintage in all four arms."""
    keys = KEY + ["lag"]
    cols = ["base", *fc.FEATURES]
    aligned = df.merge(latest[keys + cols], on=keys, suffixes=("", "_late"), validate="one_to_one")
    for name in ARMS:
        frame = aligned[df.columns].copy()
        if name.startswith("late_"):
            for c in cols:
                frame[c] = aligned[c + "_late"]
            frame["target"] = np.log(frame.revenue / frame.base)
        if "no_inventory" in name:
            frame["inventory_yoy_1"] = 0.
        yield name, frame


def errors(df, names):
    for name in names:
        df["ape_" + name] = (df[name] - df.revenue).abs() / df.revenue
    return df


def comparison(df, names, reference):
    """Paired APE differences with crossed ticker and quarter bootstrap weights."""
    if df[KEY].duplicated().any() or df.revenue.isna().any() or (df.revenue <= 0).any():
        raise ValueError("Require unique, labeled company-quarters")
    rng = np.random.default_rng(42)
    ticker, quarter = [pd.factorize(df[c], sort=True)[0] for c in KEY]
    weights = np.ones((2000, len(df)), dtype=np.int32)
    for codes in (ticker, quarter):
        n = int(codes.max()) + 1
        weights *= rng.multinomial(n, np.full(n, 1 / n), size=len(weights))[:, codes]
    weights = weights[weights.sum(axis=1) > 0]
    rows = []
    for name in names:
        ape = df["ape_" + name]
        diff = 100 * (ape - df["ape_" + reference])
        lo, hi = [None, None]
        if df.quarter.nunique() > 1 and df.ticker.nunique() > 1:
            lo, hi = np.quantile((weights @ diff.to_numpy()) / weights.sum(axis=1), [.025, .975])
        rows.append(dict(method=name, pairs=len(df), firms=df.ticker.nunique(),
                         quarters=df.quarter.nunique(), mape_pct=100 * ape.mean(),
                         median_ape_pct=100 * ape.median(),
                         wape_pct=100 * (df[name] - df.revenue).abs().sum() / df.revenue.sum(),
                         reference=reference, delta_pp=diff.mean(), boot_low_pp=lo, boot_high_pp=hi))
    return rows


def coverage(frame, day, window, minimum, experiment):
    rows = []
    for q in window:
        train, eligible = partition(frame, q, day)
        paired = eligible.target.count()
        rows.append(dict(experiment=experiment, day=day, quarter=q, as_of=fc.cutoff(q, day),
                         label_as_of=fc.cutoff(q + 1), eligible=len(eligible), paired=paired,
                         missing=len(eligible) - paired, training_rows=len(train),
                         ready=paired >= minimum and not train.empty))
    return rows


def benchmark(db, folder, end, through, days=DAYS, quarters=8, minimum=25):
    end = pd.Period(end, freq="Q")
    if not days or len(set(days)) != len(days) or quarters < 1 or minimum < 1:
        raise ValueError("Require distinct horizons and positive coverage limits")
    facts = archive(through, db)
    last = pd.Timestamp(through).date()
    if fc.cutoff(end + 1).date() > last:
        raise ValueError("Final outcome cutoff is after the archive date")
    folder.mkdir(parents=True, exist_ok=False)
    window = pd.period_range(end=end, periods=quarters, freq="Q")
    late = fc.snapshot(facts, pd.Timestamp(through, tz="America/New_York"))
    frames, audit = {}, []
    for day in days:
        frame = build(facts, end, day, last)
        arms = dict(paired_arms(frame, candidates(late, day)))
        audit.extend(coverage(frame, day, window, minimum, "asof"))
        audit.extend(coverage(arms[ARMS[0]], day, window, minimum, "matched_ablation"))
        frames[day] = frame, arms
    counts = pd.DataFrame(audit)
    counts.to_csv(folder / "coverage.csv", index=False)
    if not counts.ready.all():
        raise ValueError("Coverage insufficient. Inspect coverage.csv. No models fit.")
    estimates, diagnostics, summaries = [], [], []
    for day, (frame, arms) in frames.items():
        for q in window:
            train, test = partition(frame, q, day)
            estimates.append(predict(train, test[test.target.notna()], day))
            results = None
            for name, arm in arms.items():
                fit, score = partition(arm, q, day)
                scored = predict(fit, score[score.target.notna()], day, ["gbm"])
                if results is None:
                    results = scored[KEY + ["day", "lag", "revenue", "as_of", "label_as_of"]].copy()
                results[name] = scored.gbm
                if name in ("asof_inventory", "late_inventory"):
                    for c in ["base", *fc.FEATURES]:
                        results[name + "_" + c] = scored[c]
            diagnostics.append(results)
    actual = errors(pd.concat(estimates, ignore_index=True), METHODS)
    diagnostic = errors(pd.concat(diagnostics, ignore_index=True), ARMS)
    actual["common"] = actual.groupby(KEY).day.transform("nunique") == len(days)
    for label, data, names, ref in [("asof", actual, METHODS, "growth"),
                                     ("matched_ablation", diagnostic, ARMS, "asof_inventory")]:
        for day, group in data.groupby("day"):
            for row in comparison(group, names, ref):
                summaries.append(dict(experiment=label, day=day, **row))
    if len(days) > 1:
        common = actual[actual.common].pivot(index=KEY + ["revenue"], columns="day", values="gbm")
        if not common.empty:
            common.columns = [f"day{d}" for d in common.columns]
            names = list(common.columns)
            common = errors(common.reset_index(), names)
            if (common.groupby("quarter").size().reindex(window, fill_value=0) >= minimum).all():
                for row in comparison(common, names, f"day{max(days)}"):
                    summaries.append(dict(experiment="common_horizons", day="paired", **row))
    actual.to_csv(folder / "predictions.csv", index=False)
    diagnostic.to_csv(folder / "diagnostics.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder / "summary.csv", index=False)
    manifest(facts, folder, end=str(end), through=through, days=list(days), quarters=quarters,
             minimum=minimum, bootstrap=dict(seed=42, draws=2000))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--db", type=Path, default=fc.DB)
    parser.add_argument("--through", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--quarters", default=8, type=int)
    parser.add_argument("--days", type=int, choices=DAYS, nargs="+", default=DAYS)
    args = parser.parse_args()
    print(benchmark(args.db, args.folder, args.end, args.through, args.days, args.quarters).to_string(index=False))
