import json

import pytest

from eval import audit


def test_saved_answer_pairs():
    report = audit.audit()
    all_rows = report["splits"]["all"]
    assert all_rows["agent"]["correct"] == all_rows["stuffed"]["correct"] == 149
    assert all_rows["both_correct"] == 148 and all_rows["both_wrong"] == []
    assert all_rows["agent_only_correct"] == [133] and all_rows["stuffed_only_correct"] == [29]
    assert all_rows["agent"]["citation_flags"] == 8
    assert all_rows["stuffed"]["citation_flags"] == 307
    assert all_rows["agent"]["changed_grade_ids"] == all_rows["stuffed"]["changed_grade_ids"] == []
    assert all_rows["paired"] == {"median_extra_seconds": 2.9, "agent_faster": 52,
                                 "agent_fewer_flags": 129, "prompt_fewer_flags": 0}
    remaining = report["splits"]["remaining"]
    assert remaining["n"] == 120
    assert remaining["agent"]["correct"] == 120
    assert remaining["stuffed"]["correct"] == 119
    assert remaining["agent"]["failed_ids"] == [] and remaining["stuffed"]["failed_ids"] == [133]
    assert [row["id"] for row in report["failures"]] == [29, 133]


def test_audit_refuses_incomplete_or_duplicate_ids(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = json.dumps({"id": 1}) + "\n"
    path.write_text(row)
    with pytest.raises(ValueError, match="missing IDs"):
        audit.indexed(path)
    path.write_text(row * 2)
    with pytest.raises(ValueError, match="duplicate"):
        audit.indexed(path)


def test_regrade_uses_raw_answer_instead_of_cached_flags():
    q = dict(gold=-1, unit="pct", kind="growth")
    row = dict(q, answer="ANSWER: 1", seconds=1, sources={}, parsed=-1, correct=True)
    score = audit.regrade({1: q}, {1: row})[1]
    assert score["changed"] and not score["correct"]
    with pytest.raises(ValueError, match="kind and gold"):
        audit.regrade({1: q}, {1: dict(row, gold=1)})
