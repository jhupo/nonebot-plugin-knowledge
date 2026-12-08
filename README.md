# nonebot-plugin-knowledge

A NoneBot2 library plugin for managing knowledge bases and retrieving text chunks by vector similarity. Callers provide ordered chunks and handle document processing, authorization, and presentation.

## Install

```bash
pip install "nonebot-plugin-knowledge[sqlite]"
# Or use PostgreSQL with the pgvector extension installed.
pip install "nonebot-plugin-knowledge[postgres]"
```

Load `knowledge` as a NoneBot2 plugin. Configure a database bind in the host environment:

```dotenv
SQLALCHEMY_BINDS='{"knowledge":"sqlite+aiosqlite:///data/knowledge.sqlite3"}'
```

For PostgreSQL, use a `postgresql+psycopg://` connection string and enable `CREATE EXTENSION vector;` in the target database.

### Local embedding model

Every index uses one pinned model, so callers never choose an encoder.

| Model | Language | Dimensions | Revision |
| --- | --- | --- | --- |
| `BAAI/bge-small-zh-v1.5` | Chinese | 512 | `7999e1d3359715c523056ef9478215996d62a620` |

Download the pinned model into the Hugging Face cache used by the bot process before use:

```bash
hf download BAAI/bge-small-zh-v1.5 --revision 7999e1d3359715c523056ef9478215996d62a620 --include "*.json" "vocab.txt" "model.safetensors"
```

Loading and inference use local files. The default device is `cpu` and the default batch size is
`32`. Set `KNOWLEDGE_EMBEDDING_DEVICE` or `KNOWLEDGE_EMBEDDING_BATCH_SIZE` to override them.
`check_model` reports whether the pinned model is available in the local cache.

Apply the schema migrations with `nb orm upgrade` before starting the bot. Back up an existing
database first: migration `7f3a91c04d18` pins every index to the single model, drops all stored
vectors and index versions, and renames the index tables. Rebuild every knowledge base with
`rebuild_kb` afterwards.

## Python API

```python
from nonebot import require

require("knowledge")
from knowledge import ChunkInput, add_document, create_kb, list_kbs, search


async def example():
    await create_kb("support", name="Support", description="Product troubleshooting")
    bases = await list_kbs()
    await add_document(
        "support",
        title="VPN setup",
        source_uri="support/vpn",
        chunks=[
            ChunkInput(content="Check that the VPN client is running.", section_path="Setup"),
        ],
    )
    result = await search("VPN connection issue", kb_slugs=["support"], top_k=3)
    return bases, result.hits
```

| Area | Public operations |
| --- | --- |
| Knowledge bases | `create_kb`, `get_kb`, `list_kbs`, `update_kb`, `delete_kb`, `restore_kb` |
| Documents and chunks | `add_document`, `get_document`, `list_documents`, `update_document`, `remove_document`, `list_chunks` |
| Retrieval | `search`, `get_chunk_window` |
| Indexes and jobs | `rebuild_kb`, `list_index_versions`, `get_job`, `list_jobs`, `retry_job`, `cancel_job` |
| Diagnostics and backup | `check_health`, `check_model`, `export_archive`, `import_archive` |

Each hit includes the stored text, source references within its document, a chunk ID, and the similarity score. `search` returns the bases it queried in `searched_kbs` and the bases without an active index in `skipped_kbs`. Knowledge base deletion archives the base by default. Pass `purge=True` for permanent deletion. Catch `KnowledgeError` to inspect a domain failure's `code` and `params`.

## Upgrading from 0.2

Version 0.2.7 uses the Python API and vector search. Migrate callers of `/kb`, `add_chunks`, the document parser, and keyword or hybrid search to the current API. Pass caller-prepared `ChunkInput` records to `add_document` and use an optional `source_uri` as a document identifier. Structured backups use format version 2.

Callers of `reindex_kb` and `check_models` move to `rebuild_kb` and `check_model`. `create_kb` and `rebuild_kb` no longer accept an `embedder` argument, `search` takes `kb_slugs` instead of `kb`, and `get_kb` returns `KnowledgeBaseInfo` without model fields.

After migrating an existing database, rebuild every knowledge base, for example
`await rebuild_kb("support", wait=True)`. Search and document writes require an active index built
by the pinned model. Rebuilding preserves the stored document and chunk IDs.

## Backups

Pass a filesystem path to `export_archive` or `import_archive`. Both return the counts of
knowledge bases and documents. The archive contains active and archived bases, their metadata,
and the stored documents and ordered chunks. Import rejects existing slugs and rebuilds vectors
with the pinned model. All imported bases and indexes are committed together, so a failed import
can be retried after its cause is fixed.

See [the design document](docs/design.md) for the storage and indexing contracts.
