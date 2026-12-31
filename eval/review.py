"""Reconcile two independently completed, still-blinded claim reviews."""
import argparse
import json
from collections import Counter
from pathlib import Path

from eval import blind


def checked(path, original):
    rows = blind.read(path)
    indexed = {row["claim_id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(original):
        raise ValueError(f"Incomplete or duplicate grades in {path.name}")
    for key, row in indexed.items():
        if dict(row, label=None, evidence_note="") != original[key]:
            raise ValueError(f"Review content changed for {key}")
        if row["label"] not in ("supported", "unsupported", "unclear") or not row["evidence_note"].strip():
            raise ValueError(f"Grade and explain claim {key}")
    return indexed


def reconcile(folder, finalize=False):
    template = blind.read(folder / "review.jsonl")
    original = {r["claim_id"]: r for r in template}
    if not original or len(original) != len(template):
        raise ValueError("Require the complete, ungraded review template")
    a, b = [checked(folder / name, original) for name in ("first.jsonl", "second.jsonl")]
    disputes = {k: original[k] for k in original if a[k]["label"] != b[k]["label"]}
    if not finalize:
        # The third reader should see neither earlier judgment.
        blind.write(folder / "disputes.jsonl", disputes.values())
        blind.write(folder / "review-lock.jsonl", [dict(first=blind.digest(a), second=blind.digest(b))])
        return len(disputes)
    if blind.read(folder / "review-lock.jsonl") != [dict(first=blind.digest(a), second=blind.digest(b))]:
        raise ValueError("Initial grades changed after triage")
    decisions = checked(folder / "disputes.jsonl", disputes)
    n = len(original)
    observed = 1 - len(disputes) / n
    first, second = (Counter(r["label"] for r in grades.values()) for grades in (a, b))
    expected = sum(first[k] * second[k] for k in first) / n**2
    results = blind.report(folder, [decisions.get(k, a[k]) for k in original])
    pairs = {}
    for row in results:
        pairs.setdefault(row["id"], {})[row["system"]] = bool(
            row["correct"] and all(c["label"] == "supported" for c in row["claims"]))
    summary = dict(claims=n, disputes=len(disputes), agreement=observed,
                   cohen_kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
                   correct_and_fully_supported=pairs)
    with (folder / "agreement.json").open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["triage", "finalize"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(reconcile(args.folder, finalize=args.action == "finalize"))
