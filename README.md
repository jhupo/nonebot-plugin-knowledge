# nonebot-plugin-knowledge

Adapter-agnostic multi-knowledge-base management and hybrid retrieval plugin for NoneBot2.

## Features

- **Multi-KB Isolation**: Manage multiple independent knowledge bases (`slug`, `metadata`, per-KB chunk sizes, per-KB embedding profiles, per-KB write job locks).
- **Dual Database Backends**:
  - **SQLite**: `FTS5` + per-`IndexVersion` `sqlite-vec` (`vec0`) virtual tables (supports heterogeneous vector dimensions across KBs).
  - **PostgreSQL**: `tsvector + GIN` + `pgvector` cosine search (with optional per-version partial HNSW index).
- **Open Embedding Registry**: Built-in `openai_compatible`, `ollama`, and `local` (`sentence-transformers`) providers, auto dimension probing, pass-through headers/options, and `register_embedder_provider()`.
- **Hybrid Search & Graceful Degradation**: Parallel keyword + vector search with RRF fusion, trigram overlap deduplication, cross-KB search, and automatic keyword fallback when a remote embedder is unavailable.
- **Standalone i18n**: Pure ASCII/English Python source code with externalizable locale files in `src/knowledge/locales/` (`en.json`, `zh-CN.json`).

## Installation

```bash
# SQLite deployment
pip install "nonebot-plugin-knowledge[sqlite]"

# PostgreSQL deployment
pip install "nonebot-plugin-knowledge[postgres]"

# Add local Sentence-Transformers models if needed
pip install "nonebot-plugin-knowledge[sqlite,local]"
```

## Configuration (`.env`)

Configure only the database bind and embedding model(s) in your host `.env`:

```dotenv
SUPERUSERS=["10001"]
COMMAND_START=["/"]

# Choose SQLite OR PostgreSQL
SQLALCHEMY_BINDS='{"knowledge": "sqlite+aiosqlite:///data/knowledge.sqlite3"}'

# Single embedder profile
KNOWLEDGE_EMBEDDER='{
  "provider": "openai_compatible",
  "base_url": "https://api.example.com/v1",
  "api_key": "sk-your-key",
  "model": "BAAI/bge-m3"
}'

# Optional locale ("zh-CN" by default, or "en")
KNOWLEDGE_LOCALE="zh-CN"
```

Run database migrations before starting:

```bash
nb orm upgrade
```

## Commands

All management commands live under `/kb` (protected by `nonebot-plugin-uniperm` nodes `knowledge.read`, `knowledge.write`, and `knowledge.admin`; `SUPERUSER` bypasses by default):

- `/kb list [--all]`
- `/kb create <slug> [--name ...] [--desc ...] [--embedder ...] [--chunk-tokens ...] [--sync-dir ...]`
- `/kb info <slug>` / `/kb update <slug> ...` / `/kb delete <slug> [--purge]`
- `/kb add <slug> [<path_or_url>] [--title ...]` / `/kb add-text <slug> --title <title> <text>`
- `/kb docs <slug>` / `/kb replace <slug> <doc_id> <path_or_url>` / `/kb remove <slug> <doc_id>` / `/kb sync <slug>`
- `/kb search <slug[,slug2...]> <query> [--top-k 5] [--mode hybrid|vector|keyword]`
- `/kb reindex <slug> [--embedder ...]` / `/kb status <slug>` / `/kb jobs [<slug>]` / `/kb job <id>` / `/kb retry <id>` / `/kb cancel <id>`
- `/kb models` / `/kb check [<slug>]` / `/kb export <file>` / `/kb import <file>`

## Cross-Plugin Usage

```python
from nonebot import require

require("knowledge")
import knowledge as kb

result = await kb.search("VPN setup", kb=["it", "common"], top_k=5)
```
