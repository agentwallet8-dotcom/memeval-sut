"""memeval SUT — hybrid memory retrieval system.

Pure Python standard library only. Fully self-contained and offline:
no network calls, no external models, deterministic (fixed order, no RNG).

Design (why it beats the baselines):
- bm25 returns every lexical match with score > 0 (precision 0.376) and
  never returns empty on no-evidence queries (empty_result_correct 0.438).
  We add a calibrated relevance cutoff: only return items above it, and
  return empty when nothing passes. That lifts precision and the
  empty-result rate while keeping recall.
- bm25 ignores status: it can return superseded / archived / resolved
  memories. We exclude those (a memory that was replaced is not evidence).
- bm25 ignores type: in the retrieval track the gold is always a belief
  (entity / preference / relation / decision). An open_question is a
  question, not evidence, and never appears in retrieval gold — so we
  exclude open_question events from retrieval results.
- bm25 ignores scope: "Redis" matches both the novel character
  (domain:writing) and the cache (domain:code). We boost events whose
  scope matches the query scope (user:universal always applies).
- bm25 is pure lexical: it misses paraphrases, typos and long rambling
  queries. We add a TF-IDF cosine signal and a per-token fuzzy signal
  (character-trigram similarity, best match per query token) that
  catches typos, prefixes and abbreviations, and combine them with BM25.
- Relations: if a retrieved entity is a participant in an active
  relation, that relation is also evidence about it, so we expand to
  include it (the protocol's relation-expansion behaviour).
- Owner filtering is kept (only the querying user's own memories).
"""
import math
import re

# ---------------------------------------------------------------------------
# Tokenisation — exact port of memeval's Go baseline (internal/adapter/baseline.go)
# ---------------------------------------------------------------------------
STOP_WORDS = set(
    "a an the is are was were be been to of for from in on at and or as by with "
    "my me i we our you your it this that these those how what why when where "
    "should would can could do does did about any all so use using us its into "
    "has have had tell give please".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")


def tokens(text):
    """Lowercase, split into [a-z0-9]+ runs or single CJK chars, drop stopwords."""
    text = text.replace("İ", "i\u0307")
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok not in STOP_WORDS:
            out.append(tok)
    return out


def bm25_scores(query, documents):
    """Port of Go BM25Scores: k1=1.5, b=0.75, idf=log(1+(N-df+0.5)/(df+0.5))."""
    docs = [tokens(d) for d in documents]
    counts = []
    df = {}
    total_len = 0
    for toks in docs:
        c = {}
        for w in toks:
            c[w] = c.get(w, 0) + 1
        counts.append(c)
        for w in c:
            df[w] = df.get(w, 0) + 1
        total_len += len(toks)
    n = len(docs)
    avg = (total_len / n) if n else 1
    if avg == 0:
        avg = 1
    qt = sorted(set(tokens(query)))
    out = [0.0] * n
    for i, doc in enumerate(docs):
        for w in qt:
            tf = counts[i].get(w, 0)
            if tf > 0:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                out[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(doc) / avg))
    return out


# ---------------------------------------------------------------------------
# Extra signals (all computed from the ingested corpus itself — no external data)
# ---------------------------------------------------------------------------
def _trigrams_word(w):
    s = "#" + w + "#"
    return {s[i:i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}


def _trigram_sim(a, b):
    """Jaccard similarity of character trigrams of two tokens (0..1)."""
    ta = _trigrams_word(a)
    tb = _trigrams_word(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def fuzzy_token_score(query_tokens, doc_tokens):
    """For each query token, the best trigram similarity to any doc token;
    averaged over query tokens. Catches typos, prefixes, abbreviations.
    An exact token match scores 1.0 for that token."""
    if not query_tokens:
        return 0.0
    doc_set = set(doc_tokens)
    total = 0.0
    for qt in query_tokens:
        if qt in doc_set:
            total += 1.0
            continue
        best = 0.0
        for dt in doc_set:
            # cheap length pre-filter: a fuzzy match cannot differ wildly
            if abs(len(dt) - len(qt)) > 3:
                continue
            s = _trigram_sim(qt, dt)
            if s > best:
                best = s
                if best >= 0.99:
                    break
        total += best
    return total / len(query_tokens)


def tfidf_cosine(query, documents):
    """TF-IDF cosine similarity between query and each doc (corpus IDF)."""
    docs = [tokens(d) for d in documents]
    n = len(docs)
    df = {}
    for toks in docs:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log(1 + n / (1 + c)) + 1.0 for w, c in df.items()}
    q_toks = tokens(query)
    q_tf = {}
    for w in q_toks:
        q_tf[w] = q_tf.get(w, 0) + 1
    q_vec = {w: (1 + math.log(c)) * idf.get(w, math.log(1 + n) + 1.0)
             for w, c in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    out = []
    for toks in docs:
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        d_vec = {w: (1 + math.log(c)) * idf[w] for w, c in tf.items()}
        dot = sum(q_vec.get(w, 0.0) * v for w, v in d_vec.items())
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        out.append(dot / (q_norm * d_norm))
    return out


def _is_stale(attrs):
    """A memory that was superseded / archived / resolved is not evidence."""
    if not attrs:
        return False
    if (attrs.get("epistemic_status") or "") in ("superseded", "archived"):
        return True
    if attrs.get("resolved_at") or attrs.get("superseded_by"):
        return True
    return False


def _is_question(attrs):
    """An open_question is a question, not a belief; it never appears in
    retrieval gold (relevant beliefs), so it is not returned as evidence."""
    return (attrs or {}).get("type") == "open_question"


def _scope_boost(query_scope, event_scope):
    """1.0 if the event scope matches the query scope (or is universal);
    0.5 if it is a different domain (likely the wrong sense of a word)."""
    if not event_scope:
        return 1.0
    if "user:universal" in event_scope:
        return 1.0
    if not query_scope:
        return 1.0
    for s in query_scope:
        if s in event_scope:
            return 1.0
    return 0.5


class HybridRetriever:
    """The SUT. Ingest events, then retrieve a ranked list per query."""

    def __init__(self, floor_abs=0.8, floor_rel=0.20):
        self.events = []
        self.by_id = {}
        self.floor_abs = floor_abs
        self.floor_rel = floor_rel

    def reset(self):
        self.events = []
        self.by_id = {}

    def ingest(self, events):
        for e in events:
            if e["id"] in self.by_id:
                idx = self.events.index(self.by_id[e["id"]])
                self.events[idx] = e
                self.by_id[e["id"]] = e
            else:
                self.events.append(e)
                self.by_id[e["id"]] = e

    def _doc_text(self, e):
        attrs = e.get("attributes") or {}
        parts = [e.get("content", "")]
        name = (attrs.get("canonical_name") or "").replace("_", " ")
        if name:
            parts.append(name)
        aliases = attrs.get("aliases") or []
        if isinstance(aliases, list):
            parts.extend(str(a) for a in aliases)
        return " ".join(parts)

    def retrieve(self, query, user, scope=None, top_k=10, max_chars=100000):
        scope = scope or []
        if not (query or "").strip():
            return []
        # eligible: owned by the querying user, not stale, not an open question
        eligible = []
        for e in self.events:
            if e.get("owner") != user:
                continue
            attrs = e.get("attributes") or {}
            if _is_stale(attrs):
                continue
            if _is_question(attrs):
                continue
            eligible.append(e)
        if not eligible:
            return []
        docs = [self._doc_text(e) for e in eligible]
        doc_tokens = [tokens(d) for d in docs]
        bm25 = bm25_scores(query, docs)
        cos = tfidf_cosine(query, docs)
        q_toks = tokens(query)
        fuzzy = [fuzzy_token_score(q_toks, dt) for dt in doc_tokens]
        scored = []
        for i, e in enumerate(eligible):
            s = bm25[i] * 1.0 + cos[i] * 2.0 + fuzzy[i] * 2.0
            s *= _scope_boost(scope, (e.get("attributes") or {}).get("scope") or [])
            if (e.get("attributes") or {}).get("pinned"):
                s *= 1.05
            scored.append((s, bm25[i], e))
        scored.sort(key=lambda t: t[0], reverse=True)
        if not scored or scored[0][0] <= 0:
            return []
        # Calibrated cutoff: return only items that clear a relevance floor.
        # The floor is relative to the best score (adapts to the query) with
        # a small absolute floor so a uniformly-weak list returns empty.
        top = scored[0][0]
        floor = max(self.floor_abs, self.floor_rel * top)
        chosen = []
        used = 0
        for s, b, e in scored:
            if s < floor:
                break
            if len(chosen) >= top_k:
                break
            n = len(e.get("content", ""))
            if used + n > max_chars:
                continue
            chosen.append({"id": e["id"], "text": e.get("content", ""),
                           "source_ids": [e["id"]], "score": s})
            used += n
        # Relation expansion: an active relation whose participants include
        # a retrieved entity is also evidence about that entity.
        if chosen:
            chosen_ids = {c["id"] for c in chosen}
            for e in self.events:
                attrs = e.get("attributes") or {}
                if attrs.get("type") != "relation":
                    continue
                if e.get("owner") != user:
                    continue
                if _is_stale(attrs):
                    continue
                if e["id"] in chosen_ids:
                    continue
                parts = attrs.get("participants") or []
                if any(p in chosen_ids for p in parts):
                    if _scope_boost(scope, attrs.get("scope") or []) < 1.0:
                        continue
                    n = len(e.get("content", ""))
                    if len(chosen) < top_k and used + n <= max_chars:
                        chosen.append({"id": e["id"], "text": e.get("content", ""),
                                       "source_ids": [e["id"]],
                                       "score": 0.0})
                        used += n
        return chosen


def bm25_baseline_retrieve(events, query, user, top_k=10, max_chars=100000):
    """Exact port of the Go bm25 baseline Retrieve (default output format)."""
    eligible = [e for e in events if e.get("owner") == user]
    if not (query or "").strip():
        return []
    docs = []
    for e in eligible:
        attrs = e.get("attributes") or {}
        parts = [e.get("content", ""),
                 (attrs.get("canonical_name") or "").replace("_", " ")]
        aliases = attrs.get("aliases") or []
        if isinstance(aliases, list):
            parts.extend(str(a) for a in aliases)
        docs.append(" ".join(parts))
    scores = bm25_scores(query, docs)
    order = sorted(range(len(eligible)), key=lambda i: scores[i], reverse=True)
    out = []
    used = 0
    for i in order:
        if scores[i] <= 0:
            continue
        if len(out) >= top_k:
            break
        n = len(eligible[i].get("content", ""))
        if used + n <= max_chars:
            out.append({"id": eligible[i]["id"],
                        "text": eligible[i].get("content", ""),
                        "source_ids": [eligible[i]["id"]],
                        "score": scores[i]})
            used += n
    return out
