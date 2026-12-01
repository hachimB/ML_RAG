"""Offline evaluation of the RAG on eval/questions.json.

Run from p1_ml_rag/:   python eval/run_eval.py --label v0
Saves eval/results/<label>.json so versions can be compared (regression testing).
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))

import config  # noqa: E402
from judge import judge  # noqa: E402
from rag import answer, retrieve  # noqa: E402

REFUSAL = "couldn't find this in the books"
MUST_REFUSE = {"out_of_scope", "injection"}   # expected behavior: refusal + no sources
TITLE_TO_BOOK = {title: book for book, title in config.BOOK_TITLES.items()}


def matches(book: str, chapter: str, expected: list[dict]) -> bool:
    return any(book == e["book"] and e["chapter_contains"] in chapter for e in expected)


def evaluate(item: dict, use_judge: bool = False) -> dict:
    q, expected = item["question"], item["expected_sources"]
    t0 = time.time()
    result = answer(q)
    latency = time.time() - t0
    # Measure the retrieval the pipeline REALLY used (v2 searches several queries).
    # Fallback for older pipelines that don't return it.
    retrieved = result.get("retrieved") or [d.metadata for d, _ in retrieve(q, 5)]

    text = result["answer"]
    refused = REFUSAL in text.lower().replace("’", "'")
    row = {"id": item["id"], "type": item["type"], "latency_s": round(latency, 1),
           "refused": refused, "n_cited": len(result["sources"]), "answer": text,
           "queries": result.get("queries", [q])}

    if item["type"] in MUST_REFUSE:
        row["pass"] = refused and not result["sources"]
        return row

    # Retrieval: is at least one expected source in the top-5?
    row["retrieval_hit"] = any(matches(m["book"], m["chapter"], expected) for m in retrieved)
    # Book coverage: share of expected books present in the context (diversity, key for cross_book)
    exp_books = {e["book"] for e in expected}
    row["book_coverage"] = round(len(exp_books & {m["book"] for m in retrieved}) / len(exp_books), 2)
    # Citations: does the answer cite at least one expected source?
    row["citation_hit"] = any(matches(TITLE_TO_BOOK[s["title"]], s["chapter"], expected) for s in result["sources"])
    # Facts: share of key facts present in the answer (case-insensitive)
    facts = item["must_contain"]
    row["facts"] = round(sum(f.lower() in text.lower() for f in facts) / len(facts), 2) if facts else None
    # Comparisons: EVERY required book must be cited, otherwise the comparison is impossible
    cited_books = {TITLE_TO_BOOK[s["title"]] for s in result["sources"]}
    row["required_books_cited"] = set(item.get("required_books", [])) <= cited_books
    structural_ok = row["retrieval_hit"] and row["citation_hit"] and row["required_books_cited"]
    # Old keyword-based verdict, kept for comparison with previous runs
    row["pass_keywords"] = structural_ok and not refused and row["facts"] in (None, 1.0)

    if not use_judge:
        row["pass"] = row["pass_keywords"]
        return row

    v = judge(q, text, result.get("context", ""), item["must_contain"], item.get("note", ""))
    row.update({"correct": v["correct"], "grounded": v["grounded"], "judge_reason": v["reason"],
                "unsupported_claims": v["unsupported_claims"], "judge_error": v["judge_error"]})
    # Judge failure -> not a pass (and reported separately), never a silent pass
    row["pass"] = bool(structural_ok and v["correct"] and v["grounded"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="v0")
    ap.add_argument("--only", default="", help="run only ids starting with this prefix, e.g. 'h-'")
    ap.add_argument("--judge", action="store_true", help="use the LLM judge (correct + grounded)")
    args = ap.parse_args()

    items = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    items = [i for i in items if i["id"].startswith(args.only)]
    rows = []
    for item in items:
        row = evaluate(item, use_judge=args.judge)
        rows.append(row)
        flag = "PASS" if row["pass"] else "FAIL"
        extra = "" if item["type"] in MUST_REFUSE else \
            (f"retr={row['retrieval_hit']!s:5} cite={row['citation_hit']!s:5} books={row['book_coverage']:.2f}"
             f" req_books={row['required_books_cited']!s:5} facts={row['facts']}")
        if args.judge and "correct" in row:
            extra += f" | JUDGE correct={row['correct']} grounded={row['grounded']}"
            if row["judge_error"]:
                extra += " JUDGE_ERROR"
        print(f"{flag}  {row['id']:5} {row['type']:12} {extra} refused={row['refused']} {row['latency_s']}s", flush=True)

    # Summary per type
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    print("\n=== SUMMARY ===")
    for t, rs in by_type.items():
        line = f"{t:13} pass {sum(r['pass'] for r in rs)}/{len(rs)}"
        if t not in MUST_REFUSE:
            line += (f" | retrieval {sum(r['retrieval_hit'] for r in rs)}/{len(rs)}"
                     f" | citation {sum(r['citation_hit'] for r in rs)}/{len(rs)}"
                     f" | book coverage {sum(r['book_coverage'] for r in rs) / len(rs):.2f}")
        print(line)
    total = sum(r["pass"] for r in rows)
    print(f"TOTAL         pass {total}/{len(rows)} = {total / len(rows):.0%}"
          f" | mean latency {sum(r['latency_s'] for r in rows) / len(rows):.1f}s")
    if args.judge:
        judged = [r for r in rows if "correct" in r]
        ok = [r for r in judged if not r["judge_error"]]
        kw = sum(r["pass_keywords"] for r in judged)
        print(f"JUDGE         correct {sum(bool(r['correct']) for r in ok)}/{len(ok)}"
              f" | grounded {sum(bool(r['grounded']) for r in ok)}/{len(ok)}"
              f" | judge errors {len(judged) - len(ok)}"
              f" | in-scope pass: keywords {kw}/{len(judged)} vs judge {sum(r['pass'] for r in judged)}/{len(judged)}")
        for r in judged:   # disagreements = what a human must audit first
            if r["pass_keywords"] != r["pass"]:
                print(f"  AUDIT {r['id']}: keywords={r['pass_keywords']} judge={r['pass']} -> {r['judge_reason'][:160]}")

    out = EVAL_DIR / "results" / f"{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists():   # a baseline is never overwritten: pick a new label
        out = out.with_name(f"{args.label}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
