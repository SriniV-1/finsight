"""Local-only study checks. Fit tiny trees in tests and never require the SEC archive."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor

from finsight import forecast as fc
from finsight import ledger, study
from finsight.ingest import connect
from test_vintages import populate


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "replay.db"
    conn = connect(path)
    populate(conn)
    conn.close()
    monkeypatch.setitem(study.ESTIMATORS, "gbm", lambda: DecisionTreeRegressor(max_depth=2, random_state=0))
    monkeypatch.setitem(study.ESTIMATORS, "extra_trees", lambda: ExtraTreesRegressor(n_estimators=2, random_state=0))
    return path


def test_origins_and_day60_equivalence(db):
    facts = study.archive("2024-03-01", db)
    q = pd.Period("2023Q1")
    through = date(2024, 3, 1)
    assert fc.cutoff(q, 0).date() == date(2022, 12, 31)
    assert fc.cutoff(q, 30).date() == date(2023, 1, 30)
    assert fc.cutoff(q).date() == date(2023, 3, 1)
    assert fc.cutoff(pd.Period("2024Q1")).date() == date(2024, 2, 29)
    panel = study.build(facts, q, 60, through)
    ref = fc.panel(facts, through=through)
    pd.testing.assert_frame_equal(panel[ref.columns], ref[ref.quarter <= q].reset_index(drop=True))
    early = study.build(facts, q, 0, through)
    train, test = study.partition(early, q, 0)
    assert test.lag.eq(2).all() and len(test) == 3
    assert train.quarter.max() == q - 2 and train.label_as_of.max() <= fc.cutoff(q, 0)
    assert test.label_as_of.eq(fc.cutoff(q + 1)).all()
    assert (test.revenue.values == panel[panel.quarter == q].revenue.values).all()


def test_amendments_are_diagnostic_only(db):
    conn = connect(db)
    conn.execute("""INSERT INTO facts SELECT cik, concept, unit, start, end, val * 2, fy, fp,
                    form, '2023-03-02', accn || '-amended' FROM facts
                    WHERE end='2022-12-31' AND cik=1""")
    conn.commit()
    conn.close()
    facts = study.archive("2024-03-01", db)
    q = pd.Period("2023Q1")
    panel = study.build(facts, q, 60, date(2024, 3, 1))
    late = fc.snapshot(facts, fc.cutoff(q + 4))
    arms = dict(study.paired_arms(panel, study.candidates(late, 60)))
    assert set(arms) == set(study.ARMS)
    for arm in arms.values():
        cols = study.KEY + ["revenue", "lag", "label_as_of"]
        pd.testing.assert_frame_equal(panel[cols], arm[cols])
    assert arms["asof_no_inventory"].inventory_yoy_1.eq(0).all()
    assert arms["asof_inventory"].inventory_yoy_1.gt(0).any()
    row = (panel.ticker == "ABC") & (panel.quarter == q)
    assert np.isclose(arms["asof_inventory"].loc[row, "yoy_1"].item(), np.log(115 / 113))
    assert arms["late_inventory"].loc[row, "yoy_1"].item() > 1


def test_fixed_window_and_artifacts(db, tmp_path):
    out = tmp_path / "trial"
    report = study.benchmark(db, out, "2023Q4", "2024-03-01", quarters=2, minimum=3)
    assert len(report) == 3 * (5 + 4) + 3
    assert report.pairs.eq(6).all()
    assert np.isfinite(report[["mape_pct", "wape_pct", "median_ape_pct"]]).all().all()
    assert report.loc[report.method == report.reference, "delta_pp"].eq(0).all()
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["files"]) == 4
    for filename, sha in manifest["files"].items():
        assert study.digest(out / filename) == sha
    assert pd.read_csv(out / "predictions.csv").common.all()
    with pytest.raises(FileExistsError):
        study.benchmark(db, out, "2023Q4", "2024-03-01")
    with pytest.raises(ValueError, match="Coverage insufficient"):
        study.benchmark(db, tmp_path / "thin", "2023Q4", "2024-03-01", days=[60], quarters=1)
    assert not (tmp_path / "thin" / "predictions.csv").exists()
    with pytest.raises(ValueError, match="outcome cutoff"):
        study.benchmark(db, tmp_path / "future", "2024Q1", "2024-03-01")


def test_bootstrap_and_absolute_errors():
    frame = pd.DataFrame(dict(ticker=["A", "B", "A", "B"], quarter=[1, 1, 2, 2],
                              revenue=[100, 200, 100, 200], model=[110, 180, 110, 180],
                              growth=[120, 240, 120, 240]))
    errors = study.errors(frame, ["model", "growth"])
    item = study.comparison(errors, ["model"], "growth")[0]
    assert item["wape_pct"] == item["mape_pct"] == item["median_ape_pct"] == 10
    assert item["delta_pp"] == item["boot_low_pp"] == item["boot_high_pp"] == -10
    with pytest.raises(ValueError, match="unique"):
        study.comparison(pd.concat([errors, errors]), ["model"], "growth")


def test_prospective_freeze_and_score(db, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "MIN_FIRMS", 3)
    def clock(s):
        monkeypatch.setattr(ledger, "now", lambda: pd.Timestamp(s, tz="America/New_York"))
    saved, scored = tmp_path / "saved", tmp_path / "scored"
    clock("2023-03-01")
    with pytest.raises(ValueError, match="immediately after"):
        ledger.freeze(db, saved, 60)
    clock("2023-03-02")
    pin = ledger.freeze(db, saved, 60)
    frame = pd.read_csv(saved / "frozen.csv")
    assert len(frame) == 3 and "revenue" not in frame and "target" not in frame
    with pytest.raises(ValueError, match="complete"):
        ledger.score(db, saved, pin, scored)
    clock("2023-05-31")
    with pytest.raises(ValueError, match="external record"):
        ledger.score(db, saved, "bad", scored)
    monkeypatch.setattr(study, "predict", lambda *_: pytest.fail("tried to refit"))
    report = ledger.score(db, saved, pin, scored)
    assert report.pairs.eq(3).all()
    pd.testing.assert_frame_equal(frame, pd.read_csv(scored / "outcomes.csv")[frame.columns])
    (saved / "frozen.csv").write_text("altered")
    with pytest.raises(ValueError, match="differ"):
        ledger.score(db, saved, pin, tmp_path / "bad")


def test_snapshot_deterministic_and_cutoff_safe(db, tmp_path):
    from finsight import snapshot

    a, b = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    original = study.archive("2023-03-01", db)
    snapshot.export(db, "2023-03-01", a)
    snapshot.export(db, "2023-03-01", b)
    assert a.read_bytes() == b.read_bytes()
    pd.testing.assert_frame_equal(original, study.archive("2023-03-01", a), check_exact=True, check_dtype=False)
    assert original.filed.max() <= pd.Timestamp("2023-03-01")
    with pytest.raises(FileExistsError):
        snapshot.export(db, "2023-03-01", a)
    with pytest.raises(ValueError, match="completed"):
        study.archive("2099-01-01", a)
    original.assign(metric="rd_expense").to_csv(b, index=False)
    with pytest.raises(ValueError, match="concepts"):
        snapshot.read(b)


def test_legacy_replay_rejects_wrong_collision_dates(db, tmp_path):
    from finsight import legacy_replay

    mapping = tmp_path / "choices.csv"
    mapping.write_text("ticker,quarter,period_end\n")
    history = legacy_replay.replay(db, "2023Q3", "2024-03-01", mapping, quarters=1, minimum=3)
    assert history.inventory_yoy_1.eq(0).all() and len(history) == 3
    mapping.write_text("ticker,quarter,period_end\nABC,2023Q3,2023-07-31\n")
    with pytest.raises(ValueError, match="Period choices"):
        legacy_replay.replay(db, "2023Q3", "2024-03-01", mapping, quarters=1, minimum=3)
