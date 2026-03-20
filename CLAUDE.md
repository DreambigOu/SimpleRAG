# CLAUDE.md — RAG Project

## What this project is

A minimal RAG (Retrieval-Augmented Generation) system for querying any codebase via natural language. Built as a learning project to understand how RAG works from scratch — no frameworks, no embedding APIs.

## Key files

| File | Purpose |
|---|---|
| `ingest.py` | Auto-discovers source files from a GitHub repo or local directory, chunks them, builds TF-IDF index, saves to `index.json` |
| `query.py` | Loads `index.json`, retrieves top-4 chunks via TF-IDF cosine similarity, generates answer via Claude CLI |
| `index.json` | Generated artifact — chunks + TF-IDF vectors + IDF table. Gitignored. Do not edit manually. |

## How to run

```bash
# Build the index — public GitHub repo
python3 ingest.py --repo owner/repo

# Build the index — local directory (use for private repos)
python3 ingest.py --dir /path/to/project

# Query
python3 query.py "your question here"
python3 query.py --trace "your question"  # with full debug logging
python3 query.py                          # interactive mode
```

`index.json` is gitignored — source code from private repos is never committed.

## Architecture decisions

- **TF-IDF over neural embeddings** — no OpenAI key required; retrieval is free and local
- **Claude CLI (`claude -p`)** — uses existing Claude Code subscription, no API key or extra cost
- **`index.json` as vector store** — simple flat file, human-readable, sufficient for < 10k chunks
- **camelCase splitting + suffix stemming** — makes `validateToken` match query word `token`
- **`TOP_K = 4`** — only 4 chunks sent to Claude per query; tunable in `query.py:21`
- **Auto file discovery** — walks the repo/directory, indexes `.js`, `.ts`, `.py`, `.md` files automatically

## Extending the index

- To index more file types: add extensions to `INCLUDE_EXTENSIONS` in `ingest.py`
- To skip more directories: add to `EXCLUDE_DIRS` in `ingest.py`
- To change the Claude model: update `--model` flag in `query.py:95`
- To retrieve more chunks per query: increase `TOP_K` in `query.py:21`

## Known limitations

- TF-IDF is keyword-based — semantic queries ("what handles authentication?") may miss relevant code
- Stemmer is a simple suffix stripper — not a full Porter/Snowball stemmer
- Blocking subprocess call — one query at a time, not suitable as a shared service
- Full index loaded into RAM — fine up to ~10k chunks, needs a vector DB beyond that
