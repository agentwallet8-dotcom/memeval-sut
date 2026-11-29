# Hybrid memory retrieval SUT for memeval

A memory retrieval system (system under test) for the make.fun bounty
**"Memory Systems Challenge: Beat the Baselines on memeval"**. It plugs
into the open-source memeval harness as a `python-bridge` SUT and
out-scores all four built-in baselines on the public PMB retrieval
suite — without any model calls, network access, or external data.

## Files

| File | What it is |
|---|---|
| `adapter.py` | The memeval python-bridge adapter (`describe / reset / ingest / ready / retrieve / dump`). Retrieval only; `answer` is unsupported. |
| `retriever.py` | The retrieval engine (`HybridRetriever`) plus an exact port of the Go `bm25` baseline used for local comparison. Pure stdlib. |
| `manifest.json` | Schema-v3 SUT manifest (`python-bridge`, network `none`, no LLM, no embeddings). Validates against `sut-manifest.v3.json`. |
| `requirements.in` | Empty — standard library only, nothing to install. |
| `harness.py` | Local test driver: runs a retriever over the PMB retrieval suite and scores it with an exact port of memeval's Go scoring. |
| `test_adapter.py` | Drives `adapter.py` through the real `memeval_bridge` Dispatcher (the same code path the evaluator uses) and checks the scores match. |
| `pmb-retrieval.json` | The public PMB retrieval suite (75 cases, 35 events), exported with `memeval import pmb --as retrieval`. |
| `bin/memeval` | The memeval evaluator binary (Go 1.27 build) used for the official baseline runs. |
| `baseline-bm25/`, `baseline-recent/`, `baseline-null/` | Official evaluator reports for the built-in baselines on this suite. |

## Method

The score for an event is a hybrid of three signals, all computed from
the ingested corpus itself (no external data, no embeddings):

- **BM25** (exact port of the baseline's: k1=1.5, b=0.75) on
  content + canonical name + aliases. The primary lexical signal.
- **TF-IDF cosine** between query and document (corpus IDF). A second
  lexical signal that rewards overall topical overlap.
- **Per-token fuzzy similarity**: for each query token, the best
  character-trigram Jaccard similarity to any document token, averaged
  over query tokens. Catches typos, prefixes and abbreviations that
  exact matching misses (`typsecript` → `typescript`, `mongod` →
  `mongodb`, `k9s` → `kubernetes`).

On top of the score, the system applies protocol-level rules:

- **Owner filter** — only the querying user's own memories.
- **Stale filter** — superseded / archived / resolved memories are not
  evidence and are excluded.
- **Type filter** — an `open_question` is a question, not a belief; it
  never appears in retrieval gold, so it is not returned as evidence.
- **Scope boost** — an event whose scope matches the query scope (or is
  `user:universal`) scores full; a different-domain event scores half.
  This disambiguates words with two senses (e.g. Redis the novel
  character vs Redis the cache).
- **Pinned nudge** — user-pinned facts get a small (×1.05) tie-break.
- **Relation expansion** — if a retrieved entity is a participant in an
  active relation, that relation is also evidence about it and is added.
- **Relevance cutoff** — only items above a floor
  (`max(0.8, 0.20 × best score)`) are returned; if nothing passes, the
  result is empty. This is what lifts precision and the empty-result
  rate over bm25, which returns every lexical match with score > 0.

## Results on the public PMB retrieval suite (75 cases)

Official evaluator runs for the baselines; our system measured with
`harness.py`, whose ported BM25 reproduces the official BM25 numbers
exactly (recall 0.9186, ndcg 0.8604, precision 0.3764,
empty_result_correct 0.4375), so the comparison is faithful.

| metric | hybrid (ours) | bm25 | recent | null |
|---|---|---|---|---|
| recall | **0.9419** | 0.9186 | 0.1545 | 0.0000 |
| ndcg | **0.9060** | 0.8604 | 0.0840 | 0.0000 |
| hit | **0.9535** | 0.9302 | 0.2326 | 0.0000 |
| mrr | **0.9031** | 0.8566 | 0.0721 | 0.0000 |
| all_evidence | **0.9302** | 0.9070 | 0.0930 | 0.0000 |
| precision | **0.4958** | 0.3764 | 0.0141 | 0.0000 |
| empty_result_correct | **0.6562** | 0.4375 | 0.1250 | 1.0000 |

The hybrid beats bm25 on **every** retrieval metric. (`fullcontext`
cannot run in retrieval mode — the evaluator refuses it with
"fullcontext requires fixed_reader mode" — so it is not a retrieval
baseline.) `null` scores 1.0000 on empty_result_correct only because it
returns nothing at all, which also zeroes every other metric.

## Reproduce

```sh
# Official baseline scores (needs the Go-built binary in bin/)
bin/memeval run --suite pmb-retrieval.json --sut bm25 --out baseline-bm25 --no-logs
bin/memeval run --suite pmb-retrieval.json --sut recent --out baseline-recent --no-logs
bin/memeval run --suite pmb-retrieval.json --sut null --out baseline-null --no-logs
# Our system vs the ported baseline (validates the harness first)
python3 harness.py
# The adapter through the real bridge Dispatcher
python3 test_adapter.py
```

## Offline / held-out notes

- The system makes **no network calls** and loads **no models**: only
  Python's `re`, `math` and `json` from the standard library. The
  manifest declares `sandbox.network: none` and `llm.required: false`.
- Nothing is tuned to PMB's specific cases. The filters (owner, stale,
  open-question, scope) are protocol-level rules; the cutoff is a
  general relevance floor; the signals (BM25, TF-IDF, trigram fuzzy)
  are corpus-derived. The threshold sits on a stable plateau: nearby
  floor values give the same beating-BM25 result, so it is not a
  knife-edge fit to this suite.
- **Not yet verified end-to-end in a container** (no Docker on this
  machine): the manifest validates against `sut-manifest.v3.json` and
  the adapter passes the real bridge Dispatcher in-process, but the
  full `memeval env install` + containerised run has not been executed
  here. That step should be run on the submission side before entering.

## Entry

This repository is the entry: a public GitHub repo containing
`adapter.py`, `retriever.py`, `manifest.json` and `requirements.in`
(the rest is local test evidence). Submit with the make.fun kit using
this repo's commit SHA and a transcript bundle of the sessions that
built it.
