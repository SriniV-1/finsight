import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from eval import blind
from finsight.ingest import connect


def test_signed_answers_and_abstention():
    # COHU, question 29 in the original experiment.
    q = {"unit": "pct", "gold": -36.8592}
    assert blind.score(q, "ANSWER: +36.9 [S1]") == (False, False)
    assert blind.score(q, "ANSWER: −36.9 [S1]") == (True, False)
    assert blind.score(q, "ANSWER: ABSTAIN") == (False, True)
    assert blind.score({"gold": None}, "No answer") == (False, False)
    assert blind.score({"gold": None}, "") == (False, False)
    assert blind.score({"unit": "pp", "gold": -0.03}, "ANSWER: 0.03") == (False, False)
    assert blind.score({"gold": None}, "ANSWER: ABSTAIN") == (True, True)


def test_blind_workflow():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "local.db"
        db = connect(path)
        questions = blind.read(blind.QUESTIONS)
        periods = sorted({tuple(p) for q in questions for p in q["periods"]})
        for i, (ticker, end, form) in enumerate(periods, 1):
            cik = ["AMD", "INTC", "NVDA"].index(ticker)
            db.execute("INSERT OR IGNORE INTO companies VALUES (?, ?, ?)", (cik, ticker, ticker))
            quarter = form == "10-Q"
            d = blind.date.fromisoformat(end)
            start = d - blind.timedelta(days=90 if quarter else 364)
            for concept, value in [("Revenues", i * 100), ("OperatingIncomeLoss", 10)]:
                db.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (cik, concept, "USD", str(start), end, value, d.year, "Q1" if quarter else "FY",
                            "10-Q" if quarter else "10-K", str(d + blind.timedelta(days=40)), str(i)))
        db.commit()
        db.close()
        folder = Path(tmp) / "review"
        blind.prepare(folder, path)
        packets = blind.read(folder / "packets.jsonl")
        assert len(packets) == 8
        for system in blind.SYSTEMS:
            blind.write(folder / f"{system}.jsonl", [
                dict(id=p["id"], packet_id=p["packet_id"], model="fixture", answer="Missing.\nANSWER: ABSTAIN",
                     seconds=1, cost_usd=0)
                for p in packets])
        gold_path = folder / "gold.jsonl"
        original = gold_path.read_text()
        gold_path.write_text("")
        with TestCase().assertRaisesRegex(ValueError, "Gold answers"):
            blind.blind(folder)
        gold_path.write_text(original)
        blind.blind(folder)
        reviews = blind.read(folder / "review.jsonl")
        assert len(reviews) == 32
        assert all("system" not in r and "gold" not in r and "id" not in r for r in reviews)
        with TestCase().assertRaisesRegex(ValueError, "Label every"):
            blind.report(folder)
        (folder / "review.jsonl").write_text("".join(
            json.dumps(dict(r, label="unclear", evidence_note="fixture only")) + "\n" for r in reviews))
        private = (folder / "private.jsonl").read_text()
        review = (folder / "review.jsonl").read_text()
        (folder / "private.jsonl").write_text(private.split("\n", 1)[1])
        (folder / "review.jsonl").write_text(review.split("\n", 1)[1])
        with TestCase().assertRaisesRegex(ValueError, "Missing or altered claims"):
            blind.report(folder)
        (folder / "private.jsonl").write_text(private)
        (folder / "review.jsonl").write_text(review)
        blind.report(folder)
        results = blind.read(folder / "scored.jsonl")
        assert len(results) == 16 and sum(r["correct"] for r in results) == 4
