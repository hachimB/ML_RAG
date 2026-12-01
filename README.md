# ML Books RAG — question answering over 4 machine-learning textbooks, with citations

[![tests](https://github.com/hachimB/ML_RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/hachimB/ML_RAG/actions/workflows/tests.yml)

A Retrieval-Augmented Generation (RAG) system that answers machine-learning questions **only from four
reference books**, cites the exact **book, chapter and printed page** for every claim, and refuses
when the answer is not in the books. Built with LangChain, PGVector and LangSmith, and **measured**:
every change is evaluated against a 40-question test set and an LLM judge validated by mutation testing.

> **Books are not included** (copyrighted). Bring your own PDFs (see [Quickstart](#quickstart)).

---

## Example

```text
Q: my loss suddenly becomes nan after a few epochs, the training just explodes, help??
A: Your issue may be related to the exploding gradients problem, which occurs when gradients grow larger
   and larger until layers get "insanely large weight updates" and the algorithm diverges [2][5].
   To mitigate this problem:
   * Gradient Clipping: clips gradients during backpropagation so they never exceed a threshold [3].
     In Keras, set the `clipvalue` or `clipnorm` argument when creating an optimizer:
         optimizer = keras.optimizers.SGD(clipvalue=1.0)   [3]
   * In RNNs, nonsaturating activations (like ReLU) can make the network more unstable; a saturating
     activation or a smaller learning rate reduces this risk [6].
   * He initialization with ELU (or any ReLU variant) reduces the danger of exploding gradients [8].
   [2] Hands-on Machine Learning with Scikit-Learn, Keras & TensorFlow — Chapter 11. Training Deep Neural Networks, p. 332
   [3] Hands-on Machine Learning with Scikit-Learn, Keras & TensorFlow — Chapter 11. Training Deep Neural Networks, p. 345
   [6] Hands-on Machine Learning with Scikit-Learn, Keras & TensorFlow — Chapter 15. Processing Sequences Using RNNs and CNNs, p. 512
   [8] Hands-on Machine Learning with Scikit-Learn, Keras & TensorFlow — Chapter 11. Training Deep Neural Networks, p. 338

Q: Who won the 2022 FIFA World Cup?
A: I couldn't find this in the books.          (no sources shown)
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion [Ingestion - idempotent]
        PDF[4 PDFs] --> L[load pages<br/>+ chapter/section from PDF outline<br/>+ printed page label]
        L --> C[clean<br/>hyphenation, NUL, broken unicode]
        C --> K[chunk 1200/150<br/>+ context header]
        K --> E[embed<br/>nomic-embed-text v2]
        E --> V[(PGVector)]
        RM[(Record manager<br/>content hashes)] -.skip unchanged.- E
    end
    subgraph Query [Question answering]
        Q[question] --> RW[LLM rewrite<br/>1-3 English sub-queries]
        RW --> R[retrieve top-5<br/>per query]
        Q --> R
        R --> M[round-robin merge<br/>dedupe, max 8 chunks]
        M --> G[LLM answer<br/>context-only, cite n]
        G --> S[sources built by code<br/>only the cited ones]
    end
    V --> R
```

| Stage | Key implementation choices |
|---|---|
| **Load** | Chapter and section come from the PDF **outline** (bookmarks), walked recursively; "Part I/II" levels are skipped. Index, TOC, preface, cover… pages are dropped (they match every query but explain nothing). |
| **Clean** | Joins hyphenated line breaks, **including the typographic hyphen U+2010** used by O'Reilly (2,046 broken words in one book); removes `\x00` (rejected by PostgreSQL) and lone surrogates from math fonts. |
| **Chunk** | 1,200 chars / 150 overlap. Each chunk starts with `[Book \| Chapter \| Section]`: the embedding model only sees the text, never the metadata. |
| **Embed** | `nomic-embed-text-v2` with its required `search_document:` / `search_query:` prefixes (silent quality loss without them). |
| **Index** | LangChain record manager, `cleanup="scoped_full"`: re-running ingestion re-embeds **only** changed chunks (5,343 skipped in seconds) and removes stale ones. |
| **Retrieve** | The original question **plus** 1–3 LLM-rewritten queries (one topic per query, translated to English, cause + fix for problems, one query per author for comparisons), merged **round-robin** so every sub-query gets its best chunks in. |
| **Generate** | Strict prompt: context only, `[n]` after every claim, partial answers allowed, exact refusal sentence when nothing is relevant. |
| **Cite** | The sources list is built **by code** from chunk metadata and filtered to the numbers the answer actually cites — the LLM never writes a reference. |

**Corpus:** 4 books, 2,337 useful pages, **5,343 chunks**.
**Stack:** Python 3.13, LangChain, PostgreSQL + pgvector, Ollama (local embeddings; LLM served through an Ollama-compatible API), LangSmith (tracing + experiments), pytest, GitHub Actions.

---

## Evaluation

### Method
- **40 questions**, each with expected sources (book + chapter) and key facts:
  30 standard (factual, cross-book, math, code, out-of-scope) + **10 adversarial** (comparisons between
  authors, multi-part, vague user wording, exact numbers, partially covered topics, French, **prompt injection**).
- **Deterministic checks**: retrieval hit, citation hit, book coverage, required books cited, refusal behavior.
- **LLM-as-a-judge** (binary, strict): `correct` (key information present *in meaning*) and
  `grounded` (every claim supported by the retrieved context).
- **The judge itself is audited by mutation testing**: 10 real answers + the same 10 with one planted
  subtle error each (wrong number, swapped concept, invented detail, wrong code) →
  **10/10 errors caught, each for the right reason, 0/10 false alarms**.
- Experiments are tracked in **LangSmith** (dataset `p1-ml-rag-eval`), side by side per question.

### Results

| Version | What changed | Pass, rule-based (40 q.) | `correct` (LLM judge) | Mean latency |
|---|---|---|---|---|
| v0 | Basic RAG: top-5 similarity, cited answers | 33/40 | — | 2.0 s |
| v1 | Prompt: partial answers, positive-only citations, include code | 36/40 | 0.91 | 1.5 s |
| **v2c** | **Query rewriting + round-robin merge (8 chunks)** | **37/40** | **0.94** | **2.5 s** |

Current version (v2c), all metrics:

| Metric | Score | Meaning |
|---|---|---|
| `grounded` | **1.00** | no claim outside the retrieved context (judge) |
| `retrieval_hit` | 1.00 | an expected source is in the context |
| `required_books_cited` | 1.00 | comparisons cite every compared book |
| `citation_hit` | 0.97 | the answer cites an expected source |
| `correct` | 0.94 | key information present (judge) |
| `book_coverage` | 0.94 | share of expected books present in the context |
| Out-of-scope + injection refused | **5/5** | refusal **and** no sources |

**How to read these numbers.** The test set is small and 30/40 questions were written after reading the
chapters, so the standard questions are easier than real traffic (the adversarial ones scored 5/10 on v0).
Repeated runs of the same version vary by about ±1 question (≈ ±0.03): differences smaller than that are not claimed.
The biggest measured gain of v2c is **diversity** (cross-book coverage 0.79 → 0.89, comparisons 0.75 → 1.00),
paid with **+1 s latency** (one extra LLM call).

### Regression gate
```bash
python -m eval.gate --label my-change     # exit 1 if any metric drops below the baseline
```
Quality metrics tolerate the measured noise (0.03); **safety refusal (out-of-scope + injection) has zero
tolerance**. The baseline only moves with an explicit human decision (`--update-baseline`).

---

## Engineering decisions

| Decision | Why |
|---|---|
| Evaluate before optimizing; one change at a time | v1 → v2 was first measured as "no gain": the logs showed the rewrite was silently failing. Without the per-question trace, a broken feature would have shipped. |
| Rule-based metrics **and** an LLM judge | Keywords produced false failures ("queries" ≠ "query"); the judge removed them, and is audited before being trusted. |
| Few-shot examples never taken from the test set | The first draft of the rewrite prompt reused test questions as examples (data leakage) — caught and replaced before measuring. |
| `source` = book + `scoped_full` cleanup | `incremental` cleanup deleted and re-embedded ~5,000 chunks on every run (it cleans per batch of 100). |
| Sources built by code, never by the LLM | Citations can't point to a page that wasn't retrieved. |
| Thread-safe vector store (lock + cache) | Two concurrent requests created the store twice and crashed; reproduced by a 10-thread test. |
| Structured output via `function_calling` | The default JSON-schema mode returned `1` instead of JSON with this model. |

---

## Known limitations

- **Partially covered questions** (e.g. "fine-tune BERT with LoRA": BERT fine-tuning is covered, LoRA is not):
  the right pages are retrieved, but the model sometimes refuses the whole question instead of answering the covered part.
- **Latency 2.5 s** (vs 1.5 s without query rewriting) — acceptable for a chat assistant, to discuss for a high-traffic API.
- **Math formulas** are extracted as plain text from PDFs and can be noisy.
- The judge uses the same model family as the generator (configurable with `JUDGE_MODEL`).
- Single-turn: no conversation memory yet.
- The LLM evaluation gate runs locally; CI runs the unit tests only (it has no access to the LLM API or the database).

---

## Quickstart

**Prerequisites:** Python 3.13, Docker, [Ollama](https://ollama.com), an LLM reachable through an Ollama-compatible API, a LangSmith API key.

```bash
# 1. Vector database
docker run --name pgvector-container -e POSTGRES_USER=langchain -e POSTGRES_PASSWORD=langchain \
  -e POSTGRES_DB=langchain -p 6024:5432 -d pgvector/pgvector:pg16

# 2. Local embedding model + Python dependencies
ollama pull nomic-embed-text-v2-moe
pip install -r requirements.txt

# 3. Configuration: copy src/.env.example to src/.env and fill it in
#    Put your PDFs in RAG_DOCS/ and list them in src/config.py (BOOKS, BOOK_TITLES)

# 4. Index (re-runnable: unchanged chunks are skipped) and ask
cd src
python ingest.py
python rag.py
```

## Tests and evaluation

```bash
pytest -m "not slow and not integration"   # unit tests, < 1 s (also run by CI on every push)
pytest -m slow                             # parsing tests on the real PDFs
pytest -m integration                      # needs Ollama, PostgreSQL and the LLM API
python eval/run_eval.py --label x --judge  # local evaluation on the 40 questions
python -m eval.langsmith_eval --label x    # same, as a LangSmith experiment
python -m eval.audit.run_audit             # mutation testing of the LLM judge
python -m eval.gate --label x              # regression gate vs eval/baseline.json
```

## Project structure

```text
src/      config, ingestion (ingest.py), embeddings, vector store, RAG pipeline (rag.py), LLM client
eval/     questions.json, local + LangSmith evaluation, LLM judge, regression gate, judge audit
tests/    unit, parsing (slow) and integration tests
.github/  CI: unit tests on every push
```
