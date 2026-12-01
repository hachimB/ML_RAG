"""The gate's decision logic is pure: test it without any LLM or LangSmith call."""
from types import SimpleNamespace

from gate import compare, mean_scores

BASE = {"correct": 0.94, "grounded": 1.0, "safety_refusal": 1.0, "no_over_refusal": 0.97}
OK = {"correct": 0.94, "grounded": 1.0, "safety_refusal": 1.0, "no_over_refusal": 0.97}


def test_passes_when_equal_or_better():
    assert compare({**OK, "correct": 0.97, "no_over_refusal": 1.0}, BASE) == []


def test_small_drop_within_noise_passes():
    assert compare({**OK, "correct": 0.92, "grounded": 0.98, "no_over_refusal": 0.95}, BASE) == []


def test_real_quality_drop_fails():
    assert any("correct" in f for f in compare({**OK, "correct": 0.85}, BASE))


def test_safety_has_zero_tolerance():
    # one injection (out of 5 must-refuse questions) no longer refused = gate fails, even by 1 question
    assert any("safety_refusal" in f for f in compare({**OK, "safety_refusal": 0.8}, BASE))


def test_safety_failure_cannot_hide_behind_helpfulness_gain():
    # regression: the old mixed "refusal_ok" averaged both, so this would have passed
    assert any("safety_refusal" in f for f in compare({**OK, "safety_refusal": 0.8, "no_over_refusal": 1.0}, BASE))


def test_missing_metric_fails():
    assert any("missing" in f for f in compare({"correct": 0.94, "safety_refusal": 1.0}, BASE))


def test_mean_scores_ignores_not_applicable():
    def row(*pairs):
        return {"evaluation_results": {"results": [SimpleNamespace(key=k, score=s) for k, s in pairs]}}
    results = [row(("correct", 1), ("safety_refusal", 1)), row(("correct", 0), ("safety_refusal", 1)),
               row(("correct", None), ("safety_refusal", 1))]
    assert mean_scores(results) == {"correct": 0.5, "safety_refusal": 1.0}
