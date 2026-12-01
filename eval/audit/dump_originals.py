"""Step A of the judge audit: freeze 10 real (question, answer, context) triples.

Run from p1_ml_rag/:   python eval/audit/dump_originals.py
Why freeze? The LLM is not perfectly deterministic: the mutants (step B) must be edits
of THESE exact answers, otherwise originals and mutants would not be comparable.
"""
import json
import sys
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent
EVAL_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))

from src.rag import answer  # noqa: E402

# Varied on purpose: factual, cross-book, math, code, multi-part, exact numbers
AUDIT_IDS = ["f-06", "f-09", "f-11", "c-01", "c-05", "m-02", "k-01", "k-04", "h-04", "h-06"]


def main():
    items = {i["id"]: i for i in json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))}
    out = AUDIT_DIR / "originals.json"
    if out.exists():
        sys.exit(f"{out} already exists: delete it explicitly if you really want new originals "
                 "(mutants.json is built from it).")

    originals = []
    for qid in AUDIT_IDS:
        result = answer(items[qid]["question"])
        if not result.get("context"):
            sys.exit(f"{qid}: answer() returned no context - the judge cannot check groundedness")
        originals.append({"id": qid, "question": items[qid]["question"],
                          "answer": result["answer"], "context": result["context"]})
        print(f"{qid}: {len(result['answer'])} chars answer, {len(result['context'])} chars context")

    out.write_text(json.dumps(originals, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
