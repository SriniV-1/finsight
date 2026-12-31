"""Regression tests use only a small local SEC-shaped database."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finsight import forecast
from finsight.ingest import connect


def populate(db):
    # Each Q4 is available only by subtracting Q1-Q3 from a 10-K.
    rows = []
    for cik, ticker in enumerate(["ABC", "DEF", "GHI"], 1):
        db.execute("INSERT INTO companies VALUES (?, ?, ?)", (cik, ticker, ticker))
        for i, q in enumerate(pd.period_range("2019Q1", "2023Q4", freq="Q")):
            start, end = q.start_time.date(), q.end_time.date()
            revenue = 100 + cik * i + i % 3
            if q.quarter == 1:
                total = 0
            total += revenue
            annual = q.quarter == 4
            if annual:
                start, revenue = start.replace(month=1), total
            filed = end + pd.Timedelta(days=40)
            params = (q.year, "FY" if annual else f"Q{q.quarter}", "10-K" if annual else "10-Q",
                      str(filed), f"{ticker}-{q}")
            rows.append((cik, "Revenues", "USD", str(start), str(end), revenue, *params))
            rows.append((cik, "InventoryNet", "USD", None, str(end), 20 + i, *params))
    db.executemany("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.commit()


def test_prediction_unchanged_after_late_restatement():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.db"
        db = connect(path)
        populate(db)
        before = forecast.panel(forecast.load(path), through="2024-03-01")
        # Day 60 of 2023Q1 is March 1. Change the annual residual, seasonal
        # baseline, historical training data, inventory and the median peer.
        for cik, concept, end in [(1, "Revenues", "2022-12-31"), (1, "Revenues", "2022-03-31"),
                                  (1, "Revenues", "2020-03-31"), (1, "InventoryNet", "2022-12-31"),
                                  (2, "Revenues", "2022-12-31")]:
            db.execute("""INSERT INTO facts
                SELECT cik, concept, unit, start, end, val * 5, fy, fp, form, '2023-03-02', accn || '-amended'
                FROM facts WHERE cik=? AND concept=? AND end=?""", (cik, concept, end))
        db.commit()
        db.close()
        after = forecast.panel(forecast.load(path), through="2024-03-01")
        q = pd.Period("2023Q1")
        pd.testing.assert_frame_equal(before[before.quarter <= q], after[after.quarter <= q])
        assert after.loc[after.quarter == q, "inventory_yoy_1"].gt(0).all()
        assert not before[before.quarter == q + 1].equals(after[after.quarter == q + 1])
        a, b = [forecast.walk_forward(df, n_test=1, min_firms=3, end=str(q)) for df in (before, after)]
        assert len(a) == 3
        assert a.as_of.eq(forecast.cutoff(q)).all()
        assert np.isfinite(a[["gbm", "drift", "base"]]).all().all()
        pd.testing.assert_frame_equal(a, b)


def test_cutoff_boundary_and_late_peer():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.db"
        db = connect(path)
        populate(db)
        db.execute("UPDATE facts SET filed='2023-03-01' WHERE cik=1 AND end='2022-12-31'")
        db.execute("UPDATE facts SET filed='2023-03-02' WHERE cik=3 AND end='2022-12-31'")
        db.execute("UPDATE facts SET filed=NULL WHERE cik=2 AND concept='InventoryNet' AND end='2022-12-31'")
        db.commit()
        db.close()
        df = forecast.panel(forecast.load(path), through="2023-03-01")
        test = df[df.quarter == pd.Period("2023Q1")].set_index("ticker")
        assert set(test.index) == {"ABC", "DEF"}
        assert test.target.isna().all()
        assert test.loc["DEF", "inventory_yoy_1"] == 0
        assert np.allclose(test.sector_yoy_1, test.yoy_1.median())
        assert np.isclose(test.loc["ABC", "yoy_1"], np.log(115 / 113))


def test_reported_targets_excluded_and_missing_origin_not_reused(tmp_path):
    path = tmp_path / "test.db"
    db = connect(path)
    populate(db)
    # Simulate a January period end and filing ahead of the March 1 origin.
    db.execute("""UPDATE facts SET start='2022-11-01', end='2023-01-31', filed='2023-02-20'
                  WHERE cik=1 AND end='2023-03-31' AND concept='Revenues'""")
    db.commit()
    db.close()
    facts = forecast.load(path)
    panel = forecast.panel(facts, through="2023-03-01")
    assert set(panel[panel.quarter == pd.Period("2023Q1")].ticker) == {"DEF", "GHI"}
    # A stale database cannot offer predictions for a later scheduled origin.
    stale = forecast.panel(facts, through="2024-06-01")
    assert forecast.explain(stale, "DEF").startswith("No pending forecast")


def test_explanation_converts_log_growth_to_percentage_points(monkeypatch):
    q = pd.Period("2023Q1")
    df = pd.DataFrame([dict(ticker="ABC", quarter=q, target=np.nan, base=1e9,
                            **{k: 0.0 for k in forecast.FEATURES})])
    df["yoy_1"] = np.log(2)

    class EchoGrowth:
        def predict(self, x):
            return x.yoy_1.to_numpy()

    train = df.assign(yoy_1=np.log(1.25))
    monkeypatch.setattr(forecast, "fit_at", lambda *_: (EchoGrowth(), train))
    assert "-75.0 percentage points" in forecast.explain(df, "ABC")


def test_window_audit_refuses_thin_missing_and_short_cohorts(tmp_path):
    path = tmp_path / "test.db"
    db = connect(path)
    populate(db)
    db.close()
    panel = forecast.panel(forecast.load(path), through="2024-03-01")
    # Remove one reported outcome, not the firm's original feature row.
    panel.loc[(panel.quarter == pd.Period("2023Q4")) & (panel.ticker == "DEF"), "target"] = np.nan
    coverage = tmp_path / "coverage.csv"
    with pytest.raises(ValueError, match="1/4 quarters ready"):
        forecast.walk_forward(panel, n_test=4, min_firms=3, end="2024Q2", audit_csv=coverage)
    audit = pd.read_csv(coverage, index_col="quarter")
    assert list(audit.index) == ["2023Q3", "2023Q4", "2024Q1", "2024Q2"]
    assert list(audit.paired) == [3, 2, 0, 0]
    assert list(audit.status) == ["ready", "thin", "no outcomes", "no eligible firms"]
    assert audit.loc["2023Q4", "missing_outcomes"] == 1
    assert not audit.selected.any()
    with pytest.raises(ValueError, match="25 paired firms"):
        forecast.walk_forward(panel, end="2023Q3")
    with pytest.raises(ValueError, match="2/8 quarters ready"):
        forecast.walk_forward(panel[panel.quarter >= pd.Period("2023Q1")], min_firms=3)
    with pytest.raises(ValueError, match="Duplicate ticker"):
        forecast.window_audit(pd.concat([panel, panel.iloc[:1]]))


def test_late_first_filing_cannot_backfill_an_earlier_feature_or_label(tmp_path):
    path = tmp_path / "test.db"
    db = connect(path)
    populate(db)
    # This 10-K first arrives the day after the 2023Q1 cutoff.
    db.execute("UPDATE facts SET filed='2023-03-02' WHERE cik=3 AND end='2022-12-31'")
    db.commit()
    db.close()
    facts = forecast.load(path)
    q = pd.Period("2023Q1")
    at_origin = forecast.panel(facts, through="2023-03-01")
    later = forecast.panel(facts, through="2023-09-01")
    cols = ["ticker", "base", *forecast.FEATURES]
    pd.testing.assert_frame_equal(at_origin.loc[at_origin.quarter == q, cols],
                                  later.loc[later.quarter == q, cols])
    late = later[later.ticker == "GHI"].set_index("quarter")
    assert pd.isna(late.loc[q - 1, "target"])
    assert q not in late.index and q + 1 in late.index
