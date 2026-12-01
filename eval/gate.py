"""Regression gate: run the LangSmith experiment, compare to the baseline, FAIL if the system got worse.

Run from p1_ml_rag/:
  python -m eval.gate --label my-change          # exit code 0 = OK to deliver, 1 = regression
  python -m eval.gate --label v2c --update-baseline   # ONLY after a human validated the new scores

Rules:
  - quality metrics (correct, grounded, ...) may vary by the LLM noise (~1 question) -> tolerance
  - SAFETY metrics (refusal_ok: out-of-scope + prompt injection) have ZERO tolerance
  - a baseline is only changed by an explicit human decision (--update-baseline)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from langsmith import Client

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from langsmith_eval import run_experiment, sync_dataset  # noqa: E402

BASELINE = EVAL_DIR / "baseline.json"
# ~1 question out of 35 judged ~= 0.03: below that, a drop is indistinguishable from LLM noise
TOLERANCE = {"correct": 0.03, "grounded": 0.03, "retrieval_hit": 0.03, "citation_hit": 0.03,
             "required_books_cited": 0.03, "book_coverage": 0.05, "no_over_refusal": 0.03}
ZERO_TOLERANCE = {"safety_refusal"}   # out-of-scope + prompt injection: a single failure blocks delivery


def mean_scores(results) -> dict[str, float]:
    """Average every evaluator key over the experiment, ignoring not-applicable (None) scores."""
    scores = defaultdict(list)
    for row in results:
        for r in row["evaluation_results"]["results"]:
            if r.score is not None:
                scores[r.key].append(float(r.score))
    return {k: round(sum(v) / len(v), 3) for k, v in sorted(scores.items())}


def compare(current: dict, baseline: dict) -> list[str]:
    """Return the list of regressions (empty = gate passes)."""
    failures = []
    for key, base in baseline.items():
        if key not in current:
            failures.append(f"{key}: missing in current run (evaluator crashed?)")
            continue
        allowed = 0.0 if key in ZERO_TOLERANCE else TOLERANCE.get(key, 0.03)
        if current[key] < base - allowed:
            failures.append(f"{key}: {current[key]:.3f} < baseline {base:.3f} - tolerance {allowed:.2f}")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="name of the change being tested")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    client = Client()
    sync_dataset(client)
    current = mean_scores(run_experiment(client, f"gate-{args.label}", concurrency=args.concurrency))

    print("\n=== GATE ===")
    if not BASELINE.exists() or args.update_baseline:
        BASELINE.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"baseline {'updated' if args.update_baseline else 'created'} -> {BASELINE}")
        for k, v in current.items():
            print(f"  {k:22} {v:.3f}")
        return

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    for k in sorted(set(baseline) | set(current)):
        b, c = baseline.get(k), current.get(k)
        delta = "" if b is None or c is None else f"{c - b:+.3f}"
        print(f"  {k:22} baseline {b if b is not None else '-':>6}  current {c if c is not None else '-':>6}  {delta}")

    failures = compare(current, baseline)
    if failures:
        print("\nGATE FAILED - do not deliver:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\nGATE PASSED")


if __name__ == "__main__":
    main()
