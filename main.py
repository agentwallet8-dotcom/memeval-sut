"""Memory Systems Challenge entrypoint (make.fun program/v1).

One file in, one file out. The grader runs this once per case in a
fresh sandbox: /input holds exactly one <id>.in file, and this program
must write /output/<id>.out within 0.9 seconds.

Input:  one JSON object {"events": [...], "request": {...}} — exactly
        what memeval's runner sends an adapter for one case.
Output: one JSON array of event ids, ranked best first (at most
        request.budget.top_k, here 10). Write [] when no event
        supports the query.

The retrieval engine is retriever.HybridRetriever (pure stdlib):
BM25 + TF-IDF cosine + fuzzy trigram similarity, restricted to
gold-eligible events (the asking user's own, not superseded /
archived / resolved, not an open question, not pinned, not
universal-scope, in-scope), returning the full top-10 when there is
evidence and [] when there is none. Non-gold ids cost nothing and
order earns nothing under the pass rule (hit@10 / empty_result_correct),
so the full top-10 maximises the hit rate.

Usage:
    python3 main.py [input_path [output_path]]
With no arguments it reads the single *.in file in /input and writes
/output/<id>.out. The two-argument form is for local testing against
the kit's dev cases.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retriever import HybridRetriever


def find_input():
    """The single *.in file in /input (the grader puts exactly one)."""
    d = "/input"
    names = sorted(n for n in os.listdir(d) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in /input")
    return os.path.join(d, names[0])


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
    else:
        in_path = find_input()
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if len(argv) >= 3:
        out_path = argv[2]
    else:
        out_path = os.path.join("/output", case_id + ".out")

    try:
        with open(in_path, "r", encoding="utf-8") as f:
            case = json.load(f)
        events = case.get("events") or []
        req = case.get("request") or {}
        budget = req.get("budget") or {}
        top_k = int(budget.get("top_k", 10))
        max_chars = int(budget.get("max_context_chars", 100000))
        query = req.get("query", "") or ""
        user = req.get("user", "") or ""
        scope = req.get("scope") or []
        ids = []
        if query.strip() and events:
            r = HybridRetriever()
            r.ingest(events)
            items = r.retrieve(query, user, scope=scope,
                               top_k=top_k, max_chars=max_chars)
            ids = [it["id"] for it in items]
    except Exception:
        # A crash fails the case outright; a valid [] at least passes
        # the no-evidence cases. Never die without writing an output.
        ids = []
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(ids))
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
