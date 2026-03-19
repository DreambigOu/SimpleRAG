"""
ingest.py — Fetch files from a GitHub repo OR a local directory, chunk by
function/heading, build a TF-IDF (Term Frequency–Inverse Document Frequency) index, and save to index.json.

Usage:
    # From a public GitHub repo
    python3 ingest.py --repo owner/repo

    # From a local directory (works for private repos too)
    python3 ingest.py --dir /path/to/your/project

    # With trace logging
    python3 ingest.py --repo owner/repo --trace
    python3 ingest.py --dir /path/to/project --trace
"""

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
import base64
from collections import Counter

log = logging.getLogger(__name__)

# ── Glossary ──────────────────────────────────────────────────────────
#
# CHUNK
#   A short, self-contained slice of a source file — typically one
#   function, one class, or one markdown section. This is the unit of
#   retrieval: when a query comes in, the system finds the most relevant
#   chunks and sends only those to the LLM.
#
#   Example chunk (from calculator.js):
#     // File: calculators/investment/calculator.js
#     function calculateAllocations(params) { ... }
#
#   Stored as: {"text": "...", "source": "path/to/file.js", "tfidf": {...}}
#
# TERM
#   A single normalised word extracted from a chunk or query after
#   tokenisation and stemming. Terms are the atomic unit of TF-IDF scoring.
#
#   Example: the raw text "calculateAllocations" produces two terms:
#     "calculat" and "alloc" (after camelCase split + suffix stripping)
#
#   Terms are stored as dictionary keys in each chunk's "tfidf" field:
#     {"calculat": 0.42, "alloc": 0.38, "param": 0.21, ...}
#
# ─────────────────────────────────────────────────────────────────────

# File extensions to index
INCLUDE_EXTENSIONS = {".js", ".ts", ".py", ".md", ".txt"}

# Paths to skip when scanning a local directory
EXCLUDE_DIRS = {"node_modules", ".git", "dist", "build", ".next", "__pycache__", ".claude"}


# ── Fetch from GitHub ─────────────────────────────────────────────────

def fetch_github_file(repo: str, path: str) -> str:
    log.debug("Fetching %s from %s", path, repo)
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/contents/{path}"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        log.warning("Skipping %s — not found", path)
        return ""
    data = json.loads(result.stdout)
    content = base64.b64decode(data["content"]).decode("utf-8")
    log.debug("Fetched %s — %d bytes", path, len(content))
    return content


def list_github_files(repo: str) -> list[str]:
    """List all indexable files in a GitHub repo."""
    log.debug("Listing files in %s", repo)
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/branches/main"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        # try master
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/branches/master"],
            capture_output=True, text=True
        )
    sha = json.loads(result.stdout)["commit"]["sha"]

    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/git/trees/{sha}?recursive=1"],
        capture_output=True, text=True
    )
    tree = json.loads(result.stdout)["tree"]
    paths = [
        f["path"] for f in tree
        if f["type"] == "blob"
        and os.path.splitext(f["path"])[1] in INCLUDE_EXTENSIONS
        and not any(excl in f["path"].split("/") for excl in EXCLUDE_DIRS)
    ]
    log.debug("Found %d indexable files in repo", len(paths))
    return paths


# ── Read from local directory ─────────────────────────────────────────

def list_local_files(directory: str) -> list[str]:
    """Walk a local directory and return indexable file paths."""
    paths = []
    for root, dirs, files in os.walk(directory):
        # Prune excluded directories in-place
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for filename in files:
            if os.path.splitext(filename)[1] in INCLUDE_EXTENSIONS:
                full_path = os.path.join(root, filename)
                paths.append(full_path)
    log.debug("Found %d indexable files in directory", len(paths))
    return paths


def read_local_file(path: str) -> str:
    log.debug("Reading %s", path)
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            content = f.read()
        log.debug("Read %s — %d bytes", path, len(content))
        return content
    except Exception as e:
        log.warning("Skipping %s — %s", path, e)
        return ""


# ── Chunking ──────────────────────────────────────────────────────────

def chunk_js(content: str, filepath: str) -> list[dict]:
    """
    Split a JavaScript/TypeScript file into logical chunks.

    Splits on lines that start a new top-level declaration:
      - `// ──`       section comment headers (e.g. // ── Fetch ───)
      - `function `   named function declarations
      - `const [A-Z]` uppercase constants (e.g. const LIMITS = ...)
      - `class `      class declarations
      - `export `     ES module exports

    Each chunk is prefixed with its file path so the LLM knows where
    the code came from when it appears in the prompt.

    Chunks shorter than 50 chars are dropped — they're usually noise
    like a lone closing brace or blank comment.

    Returns a list of dicts: {"text": "...", "source": filepath}
    """
    log.debug("Chunking JS/TS file: %s", filepath)
    parts = re.split(r'\n(?=(?:\/\/ ──|function |const [A-Z_]|class |export ))', content)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part) < 50:
            continue
        chunks.append({"text": f"// File: {filepath}\n{part}", "source": filepath})
    log.debug("  → %d chunks", len(chunks))
    return chunks


def chunk_python(content: str, filepath: str) -> list[dict]:
    """
    Split a Python file into logical chunks.

    Splits on lines that start a new top-level definition:
      - `def `    function definitions
      - `class `  class definitions
      - `# ──`    section comment headers

    Each chunk is prefixed with its file path.
    Chunks shorter than 50 chars are dropped.

    Returns a list of dicts: {"text": "...", "source": filepath}
    """
    log.debug("Chunking Python file: %s", filepath)
    parts = re.split(r'\n(?=(?:def |class |# ──))', content)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part) < 50:
            continue
        chunks.append({"text": f"# File: {filepath}\n{part}", "source": filepath})
    log.debug("  → %d chunks", len(chunks))
    return chunks


def chunk_markdown(content: str, filepath: str) -> list[dict]:
    """
    Split a Markdown (or plain text) file into logical chunks.

    Splits on heading lines: `# `, `## `, or `### `.
    Each heading and its following content becomes one chunk.

    Each chunk is prefixed with an HTML comment indicating the source file.
    Chunks shorter than 50 chars are dropped.

    Returns a list of dicts: {"text": "...", "source": filepath}
    """
    log.debug("Chunking markdown file: %s", filepath)
    parts = re.split(r'\n(?=#{1,3} )', content)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part) < 50:
            continue
        chunks.append({"text": f"<!-- Source: {filepath} -->\n{part}", "source": filepath})
    log.debug("  → %d chunks", len(chunks))
    return chunks


def chunk_file(content: str, filepath: str) -> list[dict]:
    """
    Route a file to the correct chunker based on its extension.

      .js / .ts  → chunk_js()
      .py        → chunk_python()
      everything else (.md, .txt) → chunk_markdown()
    """
    ext = os.path.splitext(filepath)[1]
    if ext in {".js", ".ts"}:
        return chunk_js(content, filepath)
    elif ext == ".py":
        return chunk_python(content, filepath)
    else:
        return chunk_markdown(content, filepath)


# ── TF-IDF (Term Frequency–Inverse Document Frequency) ───────────────

def tokenize(text: str) -> list[str]:
    """
    Convert raw text into a list of normalized root tokens.

    Three steps:

    1. camelCase splitting
       Insert a space before every uppercase letter that follows a lowercase
       letter, so compound identifiers become separate words:
         "hasRaise"     → "has Raise"
         "matchPercent" → "match Percent"

    2. Tokenization
       Extract sequences of lowercase letters and digits, minimum length 2.
       This discards punctuation, operators, brackets, and single characters.

    3. Suffix stemming
       Strip common suffixes so different forms of the same word match:
         "raises"      → "raise"    (trailing 's')
         "calculating" → "calculat" (trailing 'ing')
         "allocated"   → "allocat"  (trailing 'ed')
         "allocation"  → "allocat"  (trailing 'tion')

    IMPORTANT: This exact function must run identically in both ingest.py
    and query.py. If they diverge, query tokens won't match index tokens
    and retrieval will silently break.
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


def build_tfidf(chunks: list[dict]) -> tuple[list[dict], dict]:
    """
    Compute a TF-IDF (Term Frequency–Inverse Document Frequency) vector for every chunk and return the updated chunks
    alongside the IDF table needed to score future queries.

    How it works:

    Step 1 — Tokenize all chunks
        Run every chunk's text through tokenize() to get a list of stems.

    Step 2 — Document Frequency (DF)
        Count how many chunks contain each term (not how many times, just
        whether it appears at all). A term in 180 of 196 chunks is common
        and carries little signal. A term in 2 chunks is rare and valuable.

    Step 3 — Inverse Document Frequency (IDF)
        IDF penalises common terms and rewards rare ones:

            IDF(term) = log( (N + 1) / (df + 1) ) + 1

        The +1 inside the log is smoothing — prevents division by zero for
        terms that appear in every chunk. The +1 outside ensures IDF is
        always positive (never zero), so even common terms have some weight.

        Examples (N = 196 chunks):
            term in   2 chunks → log(197/3)   + 1 = 5.18  (high — rare, high signal)
            term in 100 chunks → log(197/101) + 1 = 1.67  (low — common, low signal)
            term in 196 chunks → log(197/197) + 1 = 1.00  (minimum — appears in every chunk)

    Step 4 — TF-IDF per chunk
        For each term in a chunk:

            TF(term) = count of term in chunk / total terms in chunk
            TF-IDF(term) = TF(term) × IDF(term)

        This gives high scores to terms that are frequent in this specific
        chunk AND rare across the whole index.

    Step 5 — L2 normalisation
        "L2" refers to the L2 norm (Euclidean length) from the Lp norm family:

            L1 norm = |v₁| + |v₂| + ...          (sum of absolute values)
            L2 norm = √(v₁² + v₂² + ...)          (straight-line distance)  ← used here
            L∞ norm = max(|v₁|, |v₂|, ...)        (largest single value)

        The exponent 2 (squaring each value, then taking the square root) is
        where the name "L2" comes from. This is exactly what the code computes:

            norm = sqrt(v₁² + v₂² + ...)          # L2 norm of the chunk vector
            normalised = each score / norm          # scale to unit length (‖v‖ = 1)

        Why L2 specifically?
        Because query.py measures similarity using cosine similarity:

            cosine(a, b) = (a · b) / (‖a‖ × ‖b‖)

        If both vectors are already L2-normalised, ‖a‖ = ‖b‖ = 1, so:

            cosine(a, b) = a · b   (just a dot product — no division needed)

        This also ensures longer chunks don't automatically outscore shorter
        ones just because they contain more words.

    Returns:
        chunks  — same list, each chunk now has a "tfidf" field:
                  {"term": normalised_score, ...}  (sparse dict)
        idf     — {"term": idf_value, ...} saved separately so query.py
                  can score the query using the same weights
    """
    N = len(chunks)
    log.debug("Tokenizing %d chunks", N)
    tokenized = [tokenize(c["text"]) for c in chunks]

    # Step 2: document frequency — count how many chunks each term appears in
    df: dict[str, int] = Counter()
    for tokens in tokenized:
        # set() ensures we count once per chunk, not per occurrence
        for term in set(tokens):
            df[term] += 1
    log.debug("Vocabulary size: %d unique terms", len(df))

    # Step 3: IDF (smoothed) — rare terms get high scores, common terms get low scores
    # +1 inside prevents div/0; +1 outside keeps IDF >= 1
    idf = {term: math.log((N + 1) / (count + 1)) + 1 for term, count in df.items()}

    # Steps 4 + 5: TF-IDF then L2 normalise
    for i, chunk in enumerate(chunks):
        # Count occurrences of each term in this chunk
        tf_counts = Counter(tokenized[i])
        # Total terms in chunk (max avoids div/0 on empty chunk)
        total = max(len(tokenized[i]), 1)
        tfidf = {}
        for term, count in tf_counts.items():
            if term in idf:
                # TF × IDF: frequency in chunk × rarity across index
                tfidf[term] = (count / total) * idf[term]
        # L2 norm: √(v₁² + v₂² + ...); fallback 1.0 avoids div/0
        norm = math.sqrt(sum(v * v for v in tfidf.values())) or 1.0
        # Scale to unit length so cosine similarity = dot product
        chunk["tfidf"] = {term: val / norm for term, val in tfidf.items()}
        log.debug("  Chunk %d/%d: %d terms", i + 1, N, len(tfidf))

    return chunks, idf


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build a TF-IDF (Term Frequency–Inverse Document Frequency) RAG index from a codebase.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", metavar="OWNER/REPO", help="Public GitHub repo (e.g. owner/repo)")
    source.add_argument("--dir", metavar="PATH", help="Local directory path")
    parser.add_argument("--trace", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.trace else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(funcName)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    all_chunks = []

    if args.repo:
        log.info("Indexing GitHub repo: %s", args.repo)
        print(f"Listing files in {args.repo}...")
        files = list_github_files(args.repo)
        print(f"Found {len(files)} files to index.\n")
        for filepath in files:
            content = fetch_github_file(args.repo, filepath)
            if not content:
                continue
            chunks = chunk_file(content, filepath)
            print(f"  {filepath} → {len(chunks)} chunks")
            all_chunks.extend(chunks)

    elif args.dir:
        directory = os.path.abspath(args.dir)
        log.info("Indexing local directory: %s", directory)
        print(f"Scanning {directory}...")
        files = list_local_files(directory)
        print(f"Found {len(files)} files to index.\n")
        for filepath in files:
            content = read_local_file(filepath)
            if not content:
                continue
            # Use relative path for cleaner source labels
            rel_path = os.path.relpath(filepath, directory)
            chunks = chunk_file(content, rel_path)
            print(f"  {rel_path} → {len(chunks)} chunks")
            all_chunks.extend(chunks)

    print(f"\nBuilding TF-IDF (Term Frequency–Inverse Document Frequency) index over {len(all_chunks)} chunks...")
    all_chunks, idf = build_tfidf(all_chunks)

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.json")
    with open(output_path, "w") as f:
        json.dump({"chunks": all_chunks, "idf": idf}, f)

    print(f"Done. Saved {len(all_chunks)} chunks → index.json")


if __name__ == "__main__":
    main()
