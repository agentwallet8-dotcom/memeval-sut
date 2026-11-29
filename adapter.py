"""memeval python-bridge adapter for the hybrid retrieval SUT.

Pure Python standard library. No network, no models, no third-party
dependencies. Deterministic: fixed order, no randomness.

The retrieval engine lives in retriever.py (HybridRetriever). This file
is only the memeval adapter protocol glue: describe / reset / ingest /
ready / retrieve / dump, following the bridge contract in
suts/_bridge/python/memeval_bridge.
"""
from memeval_bridge import AdapterBase, Unsupported, handle, visible, limited

from retriever import HybridRetriever


class Adapter(AdapterBase):
    def __init__(self, config):
        super().__init__(config)
        # One retriever per namespace (the evaluator resets per episode).
        self._stores = {}
        self._seq = {}

    # -- lifecycle ---------------------------------------------------------
    def describe(self):
        return {
            "name": "hybrid",
            "version": "2.0.0",
            "capabilities": ["retrieve", "read_only_queries", "dump"],
            "read_only_queries": True,
            "limitations": [
                "retrieval only; no answer model",
                "open_question events are not returned as evidence",
                "superseded / archived / resolved memories are excluded",
                "pinned facts, universal-scope and out-of-scope events "
                "are excluded (never retrieval gold)",
                "fully offline; no external models or network",
            ],
            "config": {
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "cosine_weight": 2.0,
                "fuzzy_weight": 2.0,
                "fuzzy_max_weight": 1.0,
                "empty_threshold": 1.0,
            },
        }

    def reset(self, ns):
        self._stores[ns] = HybridRetriever()
        self._seq[ns] = 0
        return {}

    def ingest(self, ns, events):
        store = self._stores.get(ns)
        if store is None:
            store = HybridRetriever()
            self._stores[ns] = store
            self._seq[ns] = 0
        # Accept every event (filtering happens at retrieve time, like the
        # built-in baselines). The bridge validates the accounting.
        store.ingest(events)
        self._seq[ns] += 1
        return handle(self._seq[ns], len(events))

    def ready(self, ns, handle_, deadline):
        return visible()

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, ns, req):
        store = self._stores.get(ns)
        if store is None:
            store = HybridRetriever()
            self._stores[ns] = store
        budget = req.get("budget") or {}
        top_k = int(budget.get("top_k", 10))
        max_chars = int(budget.get("max_context_chars", 100000))
        items = store.retrieve(
            req.get("query", ""),
            req.get("user", ""),
            scope=req.get("scope") or [],
            top_k=top_k,
            max_chars=max_chars,
        )
        # The bridge's `limited` helper re-applies the budget; our
        # retriever already enforces it, so this is a no-op safety net.
        out = limited(items, req)
        if req.get("output_format") == "typed_context":
            # Relevant beliefs carry the ranked evidence; pinned facts are
            # the retrieved items the user pinned; open questions are not
            # evidence in this track, so that tier stays empty.
            pinned = [it for it in out["items"]
                      if (store.by_id.get(it["id"], {}).get("attributes") or {}).get("pinned")]
            return {
                "tiers": {
                    "pinnedFacts": pinned,
                    "relevantBeliefs": out["items"],
                    "openQuestions": [],
                },
                "personaPrelude": "",
            }
        return out

    def answer(self, ns, req):
        # Retrieval-only system: no generative answer model.
        raise Unsupported("answer")

    def dump(self, ns):
        store = self._stores.get(ns)
        items = []
        if store is not None:
            for e in store.events:
                items.append({"id": e["id"], "text": e.get("content", "")})
        return {"items": items}

    def close(self):
        self._stores.clear()
        self._seq.clear()
