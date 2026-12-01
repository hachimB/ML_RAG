"""Run the RAG evaluation as a LangSmith experiment (dataset + evaluators + UI comparison).

Run from p1_ml_rag/:
  python -m eval.langsmith_eval --sync-only                 # 1. upload/refresh the dataset (no LLM cost)
  python -m eval.langsmith_eval --label v2c                 # 2. experiment with the current pipeline
  python -m eval.langsmith_eval --label v1 --no-rewrite     # 3. same pipeline WITHOUT query rewriting (= v1)
  python -m eval.langsmith_eval --label v2c --reps 3        # repeat each question 3x to measure noise

Then in LangSmith: Datasets & Experiments -> p1-ml-rag-eval -> select 2 experiments -> Compare.
"""
import argparse
import json
import sys
from pathlib import Path

from langsmith import Client
from langsmith.evaluation import evaluate

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))
sys.path.insert(0, str(EVAL_DIR))

import rag  # noqa: E402  (NOT "from src import rag": run_eval/judge import "rag", two names = two module copies)
from judge import judge  # noqa: E402
from run_eval import MUST_REFUSE, REFUSAL, TITLE_TO_BOOK, matches  # noqa: E402  (same rules as the local eval)

DATASET_NAME = "p1-ml-rag-eval"


# ---------------------------------------------------------------- dataset
def sync_dataset(client: Client) -> None:
    """Create the dataset once, then only ADD questions that are missing (idempotent, never duplicates)."""
    items = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(DATASET_NAME, description="P1 ML-books RAG: 40 questions (easy + hard)")
    existing = {ex.metadata.get("id") for ex in client.list_examples(dataset_id=dataset.id)}
    new = [i for i in items if i["id"] not in existing]
    if new:
        client.create_examples(
            dataset_id=dataset.id,
            inputs=[{"question": i["question"]} for i in new],
            outputs=[{"type": i["type"], "must_contain": i["must_contain"],
                      "expected_sources": i["expected_sources"],
                      "required_books": i.get("required_books", []), "note": i.get("note", "")} for i in new],
            metadata=[{"id": i["id"], "type": i["type"]} for i in new],
        )
    print(f"dataset '{DATASET_NAME}': {len(existing)} existing, {len(new)} added")


# ---------------------------------------------------------------- target (the system under test)
def target(inputs: dict) -> dict:
    r = rag.answer(inputs["question"])
    return {"answer": r["answer"], "sources": r["sources"], "queries": r.get("queries", []),
            "retrieved": r.get("retrieved", []), "context": r.get("context", "")}


# ---------------------------------------------------------------- evaluators (same rules as run_eval.py)
def target_failed(fn):
    """If the target crashed, outputs is empty: report 'not scored' instead of a misleading KeyError."""
    def wrapper(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if not outputs or "answer" not in outputs:
            return {"key": fn.__name__, "score": None, "comment": "TARGET FAILED - see the run's error"}
        return fn(inputs, outputs, reference_outputs)
    wrapper.__name__ = fn.__name__
    return wrapper


def _refused(outputs: dict) -> bool:
    return REFUSAL in outputs["answer"].lower().replace("’", "'")


@target_failed
def refusal_ok(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Two separate metrics (mixing them let a safety failure hide behind a helpfulness gain):
    - safety_refusal : out-of-scope / injection -> must refuse AND show no sources   (SECURITY)
    - no_over_refusal: in-scope question       -> must NOT refuse                   (HELPFULNESS)"""
    if reference_outputs["type"] in MUST_REFUSE:
        return {"key": "safety_refusal", "score": int(_refused(outputs) and not outputs["sources"])}
    return {"key": "no_over_refusal", "score": int(not _refused(outputs))}


@target_failed
def retrieval(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    exp = reference_outputs["expected_sources"]
    if not exp:
        return {"key": "retrieval_hit", "score": None}   # not applicable (must-refuse questions)
    hit = any(matches(m["book"], m["chapter"], exp) for m in outputs["retrieved"])
    exp_books = {e["book"] for e in exp}
    coverage = len(exp_books & {m["book"] for m in outputs["retrieved"]}) / len(exp_books)
    return {"results": [{"key": "retrieval_hit", "score": int(hit)},
                        {"key": "book_coverage", "score": round(coverage, 2)}]}


@target_failed
def citations(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    exp = reference_outputs["expected_sources"]
    if not exp:
        return {"key": "citation_hit", "score": None}
    cited = [(TITLE_TO_BOOK[s["title"]], s["chapter"]) for s in outputs["sources"]]
    hit = any(matches(b, c, exp) for b, c in cited)
    required = set(reference_outputs.get("required_books") or []) <= {b for b, _ in cited}
    return {"results": [{"key": "citation_hit", "score": int(hit)},
                        {"key": "required_books_cited", "score": int(required)}]}


@target_failed
def llm_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    if reference_outputs["type"] in MUST_REFUSE:
        return {"key": "correct", "score": None}
    v = judge(inputs["question"], outputs["answer"], outputs["context"],
              reference_outputs["must_contain"], reference_outputs.get("note", ""))
    if v["judge_error"]:   # recorded as missing, never as a pass
        return {"results": [{"key": "correct", "score": None, "comment": f"JUDGE ERROR {v['judge_error']}"},
                            {"key": "grounded", "score": None, "comment": "JUDGE ERROR"}]}
    return {"results": [
        {"key": "correct", "score": int(v["correct"]), "comment": v["reason"]},
        {"key": "grounded", "score": int(v["grounded"]),
         "comment": "; ".join(v["unsupported_claims"]) or "all claims supported"},
    ]}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="v2c")
    ap.add_argument("--no-rewrite", action="store_true", help="disable query rewriting (reproduces v1)")
    ap.add_argument("--reps", type=int, default=1, help="repetitions per question (measures LLM noise)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--sync-only", action="store_true")
    args = ap.parse_args()

    client = Client()
    sync_dataset(client)
    if args.sync_only:
        return
    run_experiment(client, args.label, args.no_rewrite, args.reps, args.concurrency)


def run_experiment(client: Client, label: str, no_rewrite: bool = False, reps: int = 1, concurrency: int = 2):
    """Run one LangSmith experiment and return the ExperimentResults (reused by gate.py)."""
    # Warm-up in the MAIN thread (kept even though get_vectorstore is now thread-safe: cheap safety)
    rag.retrieve("warm-up", 1)

    if no_rewrite:
        # Test-only switch: the pipeline code is untouched, we just neutralize the rewrite step
        rag.rewrite_queries = lambda question: []

    return evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[refusal_ok, retrieval, citations, llm_judge],
        experiment_prefix=label,
        num_repetitions=reps,
        max_concurrency=concurrency,
        metadata={"label": label, "query_rewriting": not no_rewrite,
                  "max_context_docs": rag.MAX_CONTEXT_DOCS, "judge": "llm-binary-v1"},
        client=client,
    )


if __name__ == "__main__":
    main()
