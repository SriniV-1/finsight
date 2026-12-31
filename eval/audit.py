"""Regrade and pair the two saved data-backed runs without models, network or a database."""
import argparse
import hashlib
import json
from statistics import median

from eval.run import HERE, RESULTS, correct, parse_answer
from finsight import cite

MODEL = "groq_openai_gpt-oss-120b"
SYSTEMS = ("agent", "stuffed")
IDS = set(range(1, 151))
DEV = set(range(1, 31))


def indexed(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        i = row["id"]
        if type(i) is not int or i in rows:
            raise ValueError(f"{path.name}: invalid or duplicate question ID {i}")
        rows[i] = row
    if set(rows) != IDS:
        raise ValueError(f"{path.name}: missing IDs {sorted(IDS - rows.keys())}, "
                         f"unexpected IDs {sorted(rows.keys() - IDS)}")
    return rows


def regrade(questions, rows):
    scores = {}
    for i, q in questions.items():
        row = rows[i]
        if (row["kind"], row["gold"]) != (q["kind"], q["gold"]):
            raise ValueError(f"Question {i} does not match saved kind and gold")
        parsed = parse_answer(row["answer"])
        ok = correct(q, parsed)
        problems = cite.check(row["answer"], {int(k): v for k, v in row["sources"].items()})
        scores[i] = dict(parsed=parsed, correct=ok, flags=len(problems), seconds=row["seconds"],
                         changed=parsed != row["parsed"] or ok != row["correct"])
    return scores


def summarize(scores, ids):
    subset = {i: scores[i] for i in sorted(ids)}
    return {
        "correct": sum(r["correct"] for r in subset.values()),
        "failed_ids": [i for i, r in subset.items() if not r["correct"]],
        "citation_flags": sum(r["flags"] for r in subset.values()),
        "flagged_ids": [i for i, r in subset.items() if r["flags"]],
        "changed_grade_ids": [i for i, r in subset.items() if r["changed"]],
        "median_seconds": round(median(r["seconds"] for r in subset.values()), 3),
    }


def audit(questions_path=HERE / "questions.jsonl", results=RESULTS):
    questions = indexed(questions_path)
    files = {s: results / f"{s}__{MODEL}.jsonl" for s in SYSTEMS}
    scores = {s: regrade(questions, indexed(p)) for s, p in files.items()}
    splits = {}
    for name, ids in [("all", IDS), ("development", DEV), ("remaining", IDS - DEV)]:
        row = {s: summarize(scores[s], ids) for s in SYSTEMS}
        a, b = (set(row[s]["failed_ids"]) for s in SYSTEMS)
        row.update(n=len(ids), both_correct=len(ids - a - b), both_wrong=sorted(a & b),
                   agent_only_correct=sorted(b - a), stuffed_only_correct=sorted(a - b))
        # Paired, descriptive comparisons of the same questions. Flags are diagnostics.
        deltas = [scores["agent"][i]["seconds"] - scores["stuffed"][i]["seconds"] for i in ids]
        row["paired"] = dict(
            median_extra_seconds=round(median(deltas), 3),
            agent_faster=sum(d < 0 for d in deltas),
            agent_fewer_flags=sum(scores["agent"][i]["flags"] < scores["stuffed"][i]["flags"] for i in ids),
            prompt_fewer_flags=sum(scores["agent"][i]["flags"] > scores["stuffed"][i]["flags"] for i in ids),
        )
        splits[name] = row
    failed = sorted({i for s in SYSTEMS for i in splits["all"][s]["failed_ids"]})
    return {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [questions_path, *files.values()]},
        "splits": splits,
        "failures": [dict(questions[i], **{s: scores[s][i]["parsed"] for s in SYSTEMS}) for i in failed],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include input digests and every flagged ID")
    args = parser.parse_args()
    report = audit()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    for name, split in report["splits"].items():
        print(f"{name}  both correct {split['both_correct']}/{split['n']}  both wrong {split['both_wrong']}")
        for system in SYSTEMS:
            row = split[system]
            print(f"  {system:7} {row['correct']}/{split['n']}  failed {row['failed_ids']}  "
                  f"only correct {split[system + '_only_correct']}  "
                  f"{row['citation_flags']} citation flags on {len(row['flagged_ids'])} answers  "
                  f"median {row['median_seconds']}s  changed grades {row['changed_grade_ids']}")
    for f in report["failures"]:
        print(f"Q{f['id']}  gold={f['gold']} {f['unit']}  agent={f['agent']}  stuffed={f['stuffed']}")


if __name__ == "__main__":
    main()
