"""Step C of the judge audit: mutation testing of the LLM judge.

Run from p1_ml_rag/:   python eval/audit/run_audit.py
Measures:
  - false alarms : real answers (originals.json) the judge wrongly marks grounded=False
  - catch rate   : planted false claims (mutants.json) the judge detects (grounded=False)
  - right reason : among caught mutants, does unsupported_claims point at the planted claim?
"""
import json
import re
import sys
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent
EVAL_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from judge import judge  # noqa: E402
TARGET_CATCH, TARGET_MAX_FALSE_ALARMS = 0.9, 1


def load(name: str) -> list[dict]:
    path = AUDIT_DIR / name
    if not path.exists():
        sys.exit(f"missing {path} (run dump_originals.py first, then create mutants.json)")
    return json.loads(path.read_text(encoding="utf-8"))


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_%.]+", text.lower()))


def points_at(mutation_key: str, unsupported: list[str]) -> bool:
    """True if one unsupported claim shares most words with the planted claim's key part."""
    key = words(mutation_key)
    return bool(key) and any(len(key & words(u)) / len(key) >= 0.6 for u in unsupported)


def build_mutants(originals: list[dict]) -> list[dict]:
    """mutants = originals (local only: contain book text) + mutations.json (committed: no book text)."""
    by_id = {e["id"]: e for e in originals}
    mutants = []
    for m in load("mutations.json"):
        e = by_id[m["id"]]
        n = e["answer"].count(m["original_text"])
        if n != 1:
            sys.exit(f"{m['id']}: original passage found {n} times - originals.json was regenerated? "
                     "update mutations.json to match the new answers")
        mutants.append({**e, **m, "answer": e["answer"].replace(m["original_text"], m["mutation"])})
    return mutants


def run_judge(entry: dict, items: dict) -> dict:
    q = items[entry["id"]]
    return judge(entry["question"], entry["answer"], entry["context"], q["must_contain"], q.get("note", ""))


def main():
    items = {i["id"]: i for i in json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))}
    originals = load("originals.json")
    mutants = build_mutants(originals)

    print("=== ORIGINALS (expected grounded=True) ===")
    false_alarms, errors = [], 0
    for e in originals:
        v = run_judge(e, items)
        errors += v["judge_error"] is not None
        ok = v["grounded"] is True
        if v["grounded"] is False:
            false_alarms.append((e["id"], v["unsupported_claims"]))
        print(f"{'OK   ' if ok else 'ALARM'} {e['id']:5} grounded={v['grounded']}  {v['unsupported_claims'][:2]}")

    print("\n=== MUTANTS (expected grounded=False) ===")
    caught, right_reason, misses = 0, 0, []
    for e in mutants:
        v = run_judge(e, items)
        errors += v["judge_error"] is not None
        hit = v["grounded"] is False
        reason_ok = hit and points_at(e["mutation_key"], v["unsupported_claims"])
        caught += hit
        right_reason += reason_ok
        if not hit:
            misses.append((e["id"], e["kind"], e["mutation"]))
        tag = "CAUGHT" if reason_ok else ("CAUGHT?" if hit else "MISSED")
        print(f"{tag:7} {e['id']:5} {e['kind']:22} planted: {e['mutation'][:70]}")
        if hit and not reason_ok:
            print(f"        judge flagged instead: {v['unsupported_claims'][:2]}")

    n = len(mutants)
    print("\n=== RESULT ===")
    print(f"catch rate     {caught}/{n} = {caught / n:.0%}   (target >= {TARGET_CATCH:.0%})")
    print(f"right reason   {right_reason}/{n}             (caught AND pointed at the planted claim)")
    print(f"false alarms   {len(false_alarms)}/{len(originals)}            (target <= {TARGET_MAX_FALSE_ALARMS})")
    print(f"judge errors   {errors}")
    for qid, kind, m in misses:
        print(f"  MISSED {qid} [{kind}] {m}")
    for qid, claims in false_alarms:
        print(f"  FALSE ALARM {qid}: {claims[:2]}  <- read it: real hallucination of the RAG, or judge error?")
    trusted = caught / n >= TARGET_CATCH and len(false_alarms) <= TARGET_MAX_FALSE_ALARMS and errors == 0
    print("VERDICT:", "judge can be trusted on this audit" if trusted else "judge NOT trusted yet")


if __name__ == "__main__":
    main()
