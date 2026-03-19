"""
query.py — Load index.json, retrieve relevant chunks via TF-IDF
(Term Frequency–Inverse Document Frequency), generate answer using
the Claude CLI (no API key needed).

Usage:
    python3 query.py "How does the investment allocation priority work?"
    python3 query.py --trace "your question"   # with full debug logging
    python3 query.py                           # interactive mode
"""

import json
import logging
import math
import os
import re
import subprocess
import sys
from collections import Counter

log = logging.getLogger(__name__)

# Number of chunks sent to Claude per query — increase for broader context, decrease for focus
TOP_K = 4


# ── TF-IDF (Term Frequency–Inverse Document Frequency) retrieval ──────

def tokenize(text: str) -> list[str]:
    """
    Convert raw text into a list of normalised root tokens.

    IMPORTANT: Must stay identical to tokenize() in ingest.py.
    If they diverge, query tokens won't match index tokens and
    retrieval will silently break.
    """
    # Split camelCase: hasRaise → has Raise
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # Extract words, drop single chars
    tokens = [t for t in re.findall(r'[a-z0-9]+', text.lower()) if len(t) > 1]
    stemmed = []
    for t in tokens:
        if t.endswith('ing') and len(t) > 5:
            # calculating → calculat
            t = t[:-3]
        elif t.endswith('tion') and len(t) > 6:
            # allocation → allocat
            t = t[:-4]
        elif t.endswith('ed') and len(t) > 4:
            # allocated → allocat
            t = t[:-2]
        elif t.endswith('s') and len(t) > 3:
            # raises → raise
            t = t[:-1]
        stemmed.append(t)
    return stemmed


def query_vector(question: str, idf: dict) -> dict[str, float]:
    """
    Convert a question string into a normalised TF-IDF vector.

    Uses the same IDF table built during ingest so that term weights
    are consistent between chunks and the query. Terms not found in
    the vocabulary (i.e. not present in any indexed file) are ignored.
    """
    log.debug("Tokenizing question: %r", question)
    tokens = tokenize(question)
    log.debug("Tokens after stemming: %s", tokens)
    # Count how often each token appears in the question
    tf_counts = Counter(tokens)
    # Total tokens in question (max avoids div/0 on empty input)
    total = max(len(tokens), 1)
    vec = {}
    unknown = []
    for term, count in tf_counts.items():
        if term in idf:
            # TF × IDF: same formula as ingest.py
            vec[term] = (count / total) * idf[term]
        else:
            # Term never appeared in any indexed file — no match possible
            unknown.append(term)
    if unknown:
        log.debug("Terms not in vocabulary (ignored): %s", unknown)
    # L2 norm: √(v₁² + v₂² + ...); fallback 1.0 avoids div/0
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    # Scale to unit length so cosine similarity = dot product
    normalized = {term: val / norm for term, val in vec.items()}
    log.debug("Query vector: %d matched terms", len(normalized))
    return normalized


def cosine_similarity(a: dict, b: dict) -> float:
    """
    Compute cosine similarity between two L2-normalised TF-IDF vectors.

    Because both vectors are already unit length (scaled in ingest.py
    and query_vector()), this reduces to a simple dot product — no
    division needed. Only terms present in `a` are iterated; missing
    terms in `b` contribute 0 via dict.get().
    """
    # Dot product of two unit vectors = cosine similarity
    return sum(a.get(term, 0) * b.get(term, 0) for term in a)


def retrieve(question: str, chunks: list[dict], idf: dict, top_k: int) -> list[dict]:
    """
    Find the top_k chunks most relevant to the question.

    Scores every chunk via cosine similarity against the query vector,
    sorts descending, and returns the top_k winners. All scoring is
    local — no network call, no cost.
    """
    log.debug("Scoring %d chunks against query", len(chunks))
    # Build a TF-IDF vector for the question using the index's IDF weights
    q_vec = query_vector(question, idf)
    # Score every chunk — O(N) linear scan
    scored = [(cosine_similarity(q_vec, c["tfidf"]), c) for c in chunks]
    # Sort highest score first
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]
    for score, chunk in top:
        log.debug("  score=%.4f  source=%s", score, chunk["source"])
    # Return chunks only, scores are not needed downstream
    return [c for _, c in top]


# ── Claude CLI generation ─────────────────────────────────────────────

def answer(question: str, context_chunks: list[dict]) -> str:
    """
    Generate an answer by sending the top chunks + question to Claude CLI.

    The prompt constrains Claude to answer ONLY from the provided context,
    which prevents hallucination — Claude cannot invent APIs or logic that
    isn't in the retrieved chunks.
    """
    # Join chunks with a separator so Claude sees clear boundaries between sources
    context = "\n\n---\n\n".join(c["text"] for c in context_chunks)
    prompt = f"""You are a helpful assistant for the InvestmentOptimizer codebase \
(a personal finance calculator suite at runyournumber.com).
Answer the question based ONLY on the code and documentation provided below.
Be specific — reference function names, file paths, and logic where relevant.

CONTEXT:
{context}

QUESTION: {question}"""

    log.debug("Prompt length: %d chars — calling claude CLI\n%s\n%s", len(prompt), "─" * 60, prompt)
    # Pipe the prompt to claude -p (non-interactive print mode)
    result = subprocess.run(
        ["claude", "-p", "--model", "claude-haiku-4-5-20251001"],
        input=prompt,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        log.error("claude CLI failed (exit %d): %s", result.returncode, result.stderr.strip())
        return f"Error from claude CLI: {result.stderr.strip()}"
    log.debug("claude CLI returned %d chars", len(result.stdout))
    return result.stdout.strip()


# ── Main ──────────────────────────────────────────────────────────────

def main():
    # --trace can appear anywhere in args — strip it before treating remainder as the question
    trace = "--trace" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--trace"]

    logging.basicConfig(
        level=logging.DEBUG if trace else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(funcName)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # index.json must exist — run ingest.py first if missing
    index_path = os.path.join(os.path.dirname(__file__), "index.json")
    if not os.path.exists(index_path):
        print("Error: index.json not found — run ingest.py first.")
        exit(1)

    log.info("Loading index from %s", index_path)
    with open(index_path) as f:
        data = json.load(f)
    # chunks: list of {text, source, tfidf} dicts
    chunks = data["chunks"]
    # idf: {term: idf_weight} — needed to score the query with the same weights used at index time
    idf = data["idf"]
    log.info("Loaded %d chunks, %d vocabulary terms", len(chunks), len(idf))

    if args:
        # Single question passed as CLI argument
        run_query(" ".join(args), chunks, idf)
    else:
        print(f"\nInteractive RAG {'[trace ON]' if trace else '(use --trace to enable logs)'} — Ctrl+C to exit\n")
        while True:
            try:
                question = input("Q: ").strip()
                if not question:
                    continue
                run_query(question, chunks, idf)
            except KeyboardInterrupt:
                print("\nBye.")
                break


def run_query(question: str, chunks: list[dict], idf: dict):
    log.info("=== New query: %r ===", question)
    # Retrieve top-k most relevant chunks locally
    top_chunks = retrieve(question, chunks, idf, TOP_K)

    print("\nRetrieved from:")
    for c in top_chunks:
        print(f"  - {c['source']}")
    print()

    # Send chunks + question to Claude and print the answer
    result = answer(question, top_chunks)
    print(f"A: {result}\n")
    print("-" * 60 + "\n")
    log.info("=== Query complete ===")


if __name__ == "__main__":
    main()
