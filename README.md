# SimpleRAG

A minimal Retrieval-Augmented Generation (RAG) system that lets you ask natural language questions about any codebase and get answers grounded in the actual source code.

**No OpenAI key required.** Uses TF-IDF for retrieval (free, local) and the Claude CLI for generation (uses your existing Claude Code subscription).

Works with any public GitHub repo or local directory — including private repos.

---

## What is RAG?

RAG is a technique for improving LLM responses by grounding them in external knowledge:

1. **Index** — documents are chunked and stored with search vectors
2. **Retrieve** — when a question comes in, find the most relevant chunks
3. **Augment** — inject those chunks into the LLM prompt as context
4. **Generate** — the LLM answers using the retrieved context, not guesswork

**Key benefit:** the LLM only sees the 4 most relevant code snippets per query — not the entire codebase. This keeps answers accurate, fast, and cost-efficient.

---

## How This Implementation Works

### Retrieval: TF-IDF (keyword-based, local)

Instead of neural embeddings (which require an API key), this project uses **TF-IDF** — a classical information retrieval technique:

- **TF (Term Frequency):** how often a word appears in a chunk
- **IDF (Inverse Document Frequency):** how rare that word is across all chunks
- **TF-IDF score:** high for words that appear often in one chunk but rarely elsewhere — these are the most signal-rich words

The query goes through the same tokenizer as the index (camelCase splitting + suffix stemming), producing a sparse vector that's compared against every chunk via cosine similarity.

### Generation: Claude CLI

The top 4 retrieved chunks are packaged into a prompt and piped to `claude -p`. Claude answers based only on the provided context, which prevents hallucination.

### Pipeline

```
ingest.py (run once)                   query.py (run anytime)
─────────────────────────────          ──────────────────────────────
GitHub repo  OR  local dir             Load index.json into RAM
        ↓                                      ↓
Auto-discover .js .ts .py .md          Tokenize + stem the question
        ↓                                      ↓
Chunk by function / heading            Cosine similarity → top 4 chunks
        ↓                                      ↓
Tokenize + stem each chunk             Pipe prompt to: claude -p
        ↓                                      ↓
TF-IDF vectors (sparse dicts)          Print answer
        ↓
Save to index.json (gitignored)
```

---

## Setup

### Prerequisites

| Tool | Required for | Install |
|---|---|---|
| Python 3.9+ | Everything | [python.org](https://python.org) |
| `claude` CLI | Generating answers (`query.py`) | [claude.ai/code](https://claude.ai/code) |
| `gh` CLI | GitHub repo mode only (`--repo`) | [cli.github.com](https://cli.github.com/) |

> If you only use `--dir` (local directory), you do **not** need `gh`.

```bash
# Authenticate claude CLI (one-time)
claude login

# Authenticate gh CLI (only if using --repo)
gh auth login

# Install Python dependency
pip3 install anthropic
```

### Install

```bash
git clone <this repo>
cd RAG
```

---

## Usage

### Step 1 — Build the index (run once, or when the source changes)

```bash
# From a public GitHub repo
python3 ingest.py --repo owner/repo

# From a local directory (works for private repos too)
python3 ingest.py --dir /path/to/your/project
```

Auto-discovers all `.js`, `.ts`, `.py`, and `.md` files. Skips `node_modules`, `dist`, `.git`, and other noise directories. Saves everything to `index.json`.

> `index.json` is gitignored — your source code never gets committed to this repo.

### Step 2 — Ask questions

```bash
# Single question
python3 query.py "How does authentication work?"

# Interactive mode
python3 query.py
```

### Trace mode (for debugging)

```bash
python3 ingest.py --repo owner/repo --trace
python3 query.py --trace "your question"
```

With `--trace` you see every step: tokens matched, similarity scores per chunk, full prompt sent to Claude, and response size.

---

## Example Questions

These were tested against the [InvestmentOptimizer](https://github.com/DreambigOu/InvestmentOptimizer) codebase:

```bash
python3 query.py "How does the investment allocation priority work?"
python3 query.py "What happens when the user enables raises?"
python3 query.py "What are the 2026 contribution limits?"
python3 query.py "How is compound interest calculated?"
python3 query.py "Where is user data saved between sessions?"
python3 query.py "How does calculateYearByYearGrowth differ from calculateAllocations?"
```

---

## Architecture

### Chunking strategy

| File type | Split on |
|---|---|
| `.js` / `.ts` | `function`, `export`, `const` (uppercase), `class`, `// ──` headers |
| `.py` | `def`, `class`, `# ──` headers |
| `.md` / `.txt` | `#`, `##`, `###` headings |

Chunks shorter than 50 characters are discarded as noise.

### Tokenizer

```
"hasRaise"    → ["has", "raise"]      (camelCase split)
"raises"      → ["raise"]             (strip trailing 's')
"calculating" → ["calculat"]          (strip 'ing')
"allocated"   → ["allocat"]           (strip 'ed')
```

The same tokenizer runs at index time and query time — this is critical for matching.

---

## Tuning

| Setting | Location | Effect |
|---|---|---|
| `TOP_K = 4` | `query.py:21` | Number of chunks sent to Claude. Increase for broader context, decrease for focus. |
| `--model` flag | `query.py:95` | Swap `claude-haiku-4-5-20251001` → `claude-sonnet-4-6` for harder questions |
| `INCLUDE_EXTENSIONS` | `ingest.py:14` | Add/remove file types to index |
| `EXCLUDE_DIRS` | `ingest.py:17` | Add/remove directories to skip |
| Min chunk size `< 50` | `ingest.py:109,120` | Raise to filter out more noise |

---

## Pros and Cons

### Pros
- No API key needed for indexing — entirely local
- Zero cost for retrieval — runs on your machine in < 1ms
- Uses your Claude Code subscription for generation — no extra charges
- Works with private repos via `--dir` — nothing leaves your machine during indexing
- Fully observable with `--trace` — every decision is logged
- `index.json` is human-readable — easy to inspect and debug

### Cons
- **Keyword matching only** — TF-IDF won't match synonyms or semantic meaning
- **Stemming is fragile** — custom suffix stripping misses edge cases
- **Full index loads into RAM** — works up to ~10k chunks comfortably
- **Blocking CLI call** — one query at a time; not suitable for concurrent users

---

## Scalability

| Chunks | Repo size | RAM usage | Query time | Verdict |
|---|---|---|---|---|
| 200 (current) | ~500 KB | ~1 MB | < 1ms | Fine |
| 10,000 | ~10 MB | ~50 MB | ~50ms | Fine |
| 100,000 | ~100 MB | ~500 MB | ~500ms | Slow |
| 1,000,000 | ~1 GB | ~5 GB | 5+ seconds | Broken |

### Upgrade path

| Problem | Current | Upgrade to |
|---|---|---|
| Retrieval at scale | TF-IDF flat file | ChromaDB / pgvector / Pinecone |
| Semantic search | TF-IDF keywords | OpenAI `text-embedding-3-small` |
| Concurrent users | Blocking subprocess | FastAPI + async Anthropic SDK |
| Chunking accuracy | Regex-based | AST-aware (tree-sitter) |

---

## RAG vs Memory (MD files)

| | MD File Memory | RAG |
|---|---|---|
| Like... | Sticky notes on your desk | A searchable library |
| Size | Small (context window limited) | Unlimited |
| Access | Always loaded | Fetched on demand |
| Relevance filtering | None | Similarity search |
| Best for | Preferences, conventions | Large docs, codebases |
