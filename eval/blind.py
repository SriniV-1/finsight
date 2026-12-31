"""Freeze same-data packets, blind paired responses, and score independent filing reviews offline."""
import argparse
import hashlib
import json
import math
import random
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from statistics import median

from eval.run import correct
from finsight import metrics
from finsight.ingest import DB

QUESTIONS = Path(__file__).with_name("challenge.jsonl")
SYSTEMS = ("agent", "stuffed")
INSTRUCTIONS = ("Use only the supplied evidence. Cite each claim with [S#]. "
                "End with ANSWER: <signed number without units or commas> or "
                "ANSWER: ABSTAIN if the evidence is insufficient.")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def gold(operation, evidence):
    if operation == "abstain":
        return None
    a, b = evidence[:2]
    x, y = a["revenue"], b["revenue"]
    if operation == "margin_gap":
        return 100 * (a["operating_income"] / x - b["operating_income"] / y)
    if operation == "operating_difference":
        return a["operating_income"] - b["operating_income"]
    return {"difference": x - y, "share": 100 * x / y, "growth": 100 * (x - y) / y}[operation]


def prepare(folder, db_path=DB):
    """Use original filings only, never a later annual report's comparative periods."""
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        facts = metrics.load(db, {"revenue", "operating_income"})
        ciks = dict(db.execute("SELECT ticker, cik FROM companies"))
    docs = {}
    questions = read(QUESTIONS)
    for q in questions:
        for ticker, end, form in q["periods"]:
            f = facts[(facts.ticker == ticker) & (facts.end == end) & (facts.form == form)]
            f = f[((f.form == "10-K") & f.days.between(350, 380)) |
                  ((f.form == "10-Q") & f.days.between(80, 100))]
            deadline = date.fromisoformat(end) + timedelta(days=100)
            f = f[f.filed.between(end, str(deadline))]
            if f.empty:
                raise ValueError(f"Missing contemporaneous filing for {ticker} {end}")
            first = f.sort_values(["filed", "accn"]).iloc[0]
            selected = metrics.pick(f[f.accn == first.accn])
            values = selected.set_index("metric").val.to_dict()
            if selected.start.nunique() != 1 or set(values) != {"revenue", "operating_income"}:
                raise ValueError(f"Incomplete filing for {ticker} {end}")
            accession = first.accn
            url = (f"https://www.sec.gov/Archives/edgar/data/{ciks[ticker]}/"
                   f"{accession.replace('-', '')}/{accession}-index.html")
            docs[ticker, end, form] = dict(ticker=ticker, start=selected.start.iloc[0], end=end, form=form,
                                     filed=first.filed, accession=accession, url=url, unit="USD", **values)
    packets, keys = [], []
    for q in questions:
        evidence = [docs[tuple(p)] for p in q["periods"]]
        sources = {f"S{i}": doc for i, doc in enumerate(sorted(evidence, key=lambda d: d["accession"]), 1)}
        packet = dict(id=q["id"], question=q["question"], instructions=INSTRUCTIONS, sources=sources)
        packets.append(dict(packet, packet_id=digest(packet)))
        keys.append(dict(id=q["id"], kind=q["kind"], unit=q["unit"], gold=gold(q["operation"], evidence)))
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "packets.jsonl", packets)
    write(folder / "gold.jsonl", keys)


def paired(folder):
    packets = read(folder / "packets.jsonl")
    questions = {q["id"]: q for q in read(QUESTIONS)}
    if len(packets) != len(questions) or {p["id"] for p in packets} != questions.keys():
        raise ValueError("Incomplete or duplicate evidence packets")
    golds = []
    for packet in packets:
        q = questions[packet["id"]]
        docs = {(d["ticker"], d["end"], d["form"]): d for d in packet["sources"].values()}
        evidence = [docs[tuple(p)] for p in q["periods"]]
        if (packet["question"] != q["question"] or packet["instructions"] != INSTRUCTIONS
                or len(packet["sources"]) != len(evidence)):
            raise ValueError("Packet does not match frozen challenge")
        golds.append(dict(id=q["id"], kind=q["kind"], unit=q["unit"], gold=gold(q["operation"], evidence)))
    if sorted(golds, key=lambda r: r["id"]) != sorted(read(folder / "gold.jsonl"), key=lambda r: r["id"]):
        raise ValueError("Gold answers do not match frozen packets")
    outputs = []
    for system in SYSTEMS:
        rows = read(folder / f"{system}.jsonl")
        indexed = {r["id"]: r for r in rows}
        if len(rows) != len(indexed) or set(indexed) != {p["id"] for p in packets}:
            raise ValueError(f"Incomplete or duplicate answers for {system}")
        for p in packets:
            row = indexed[p["id"]]
            if (row["packet_id"] != p["packet_id"] or
                    digest({k: v for k, v in p.items() if k != "packet_id"}) != p["packet_id"]):
                raise ValueError("Evidence packet mismatch")
            measures = (row["seconds"], row["cost_usd"])
            if not row["answer"].strip() or not all(math.isfinite(x) and x >= 0 for x in measures):
                raise ValueError("Require a response, latency and measured cost")
            outputs.append((system, p, row))
    if len({r["model"] for _, _, r in outputs}) != 1:
        raise ValueError("Use one model for both systems")
    return outputs


def split_claims(answer):
    return re.split(r"(?<=[.!?])\s+|\n+", answer.strip())


def blind(folder):
    outputs = paired(folder)
    random.SystemRandom().shuffle(outputs)
    reviews, key = [], []
    for index, (system, packet, row) in enumerate(outputs):
        # Keep all sentences, including the final answer and explicit abstentions.
        for n, claim in enumerate(split_claims(row["answer"])):
            cid = f"{index:04}-{n:02}"
            reviews.append(dict(claim_id=cid, question=packet["question"], sources=packet["sources"],
                                claim=claim, label=None, evidence_note=""))
            key.append(dict(claim_id=cid, system=system, id=row["id"], response=digest(row),
                            review=digest(reviews[-1])))
    write(folder / "private.jsonl", key)
    write(folder / "review.jsonl", reviews)


def score(q, answer):
    """A malformed or missing answer never counts as an intentional abstention."""
    if not answer.strip():
        return False, False
    last = answer.strip().splitlines()[-1].strip().replace("−", "-")
    match = re.fullmatch(r"ANSWER:\s*(ABSTAIN|[+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*\[S\d+\])*", last)
    token = match[1] if match else None
    if token == "ABSTAIN":
        return q["gold"] is None, True
    if token is None or q["gold"] is None:
        return False, False
    value = float(token)
    if q["gold"] != 0 and value * q["gold"] <= 0:
        return False, False
    if q["unit"] == "usd":
        return abs(value - q["gold"]) <= .01 * abs(q["gold"]), False
    return correct(q, value), False


def report(folder, reviews=None):
    if reviews is None:
        reviews = read(folder / "review.jsonl")
    key = read(folder / "private.jsonl")
    labels = {r["claim_id"]: r for r in reviews}
    if len(reviews) != len(key) or set(labels) != {k["claim_id"] for k in key}:
        raise ValueError("Review all claims exactly once")
    golds = {r["id"]: r for r in read(folder / "gold.jsonl")}
    results = []
    for system, _, row in paired(folder):
        q = golds[row["id"]]
        ok, abstained = score(q, row["answer"])
        claims = []
        for k in key:
            if (k["system"], k["id"]) != (system, row["id"]):
                continue
            review = labels[k["claim_id"]]
            if digest(row) != k["response"] or digest(dict(review, label=None, evidence_note="")) != k["review"]:
                raise ValueError("Answer or claim changed after blinding")
            if review["label"] not in ("supported", "unsupported", "unclear") or not review["evidence_note"].strip():
                raise ValueError("Label every claim and record filing evidence")
            claims.append(review)
        if [r["claim"] for r in claims] != split_claims(row["answer"]):
            raise ValueError("Missing or altered claims in the private mapping")
        results.append(dict(row, system=system, gold=q["gold"], correct=ok,
                            abstained=abstained, claims=claims))
    write(folder / "scored.jsonl", results)
    for system in SYSTEMS:
        rows = [r for r in results if r["system"] == system]
        nums = [r for r in rows if r["gold"] is not None]
        claims = [c for r in rows for c in r["claims"]]
        print(system, f"numeric={sum(r['correct'] for r in nums)}/{len(nums)}",
              f"supported={sum(c['label'] == 'supported' for c in claims)}/{len(claims)}",
              f"correct abstentions={sum(r['correct'] for r in rows if r['gold'] is None)}/{len(rows)-len(nums)}",
              f"false abstentions={sum(r['abstained'] for r in nums)}",
              f"median seconds={median(r['seconds'] for r in rows):.2f}",
              f"total USD={sum(r['cost_usd'] for r in rows):.6f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "blind", "report"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "blind": blind, "report": report}[args.action](args.folder)
