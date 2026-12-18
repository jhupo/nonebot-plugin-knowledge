# nonebot-plugin-knowledge

A NoneBot2 library plugin for knowledge bases, documents and ordered text chunks. Vector retrieval and bot commands are opt-in. The Python API does not enforce user permissions; callers must authorize requests.

## Install

Download the wheel from [GitHub Releases](https://github.com/jhupo/nonebot-plugin-knowledge/releases) and install it from the download directory. Choose the extras you need:

```bash
pip install ./nonebot_plugin_knowledge-0.3.0-py3-none-any.whl
pip install "./nonebot_plugin_knowledge-0.3.0-py3-none-any.whl[sqlite,commands]"
pip install "./nonebot_plugin_knowledge-0.3.0-py3-none-any.whl[postgres,commands]"
```

Load `knowledge` as a NoneBot2 plugin. Configure `nonebot-plugin-orm` with the appropriate async driver. For example:

```dotenv
SQLALCHEMY_BINDS='{"knowledge":"sqlite+aiosqlite:///data/knowledge.sqlite3"}'
# Omit both settings below for document-only mode.
KNOWLEDGE_VECTOR_EXTENSION=@sqlite
KNOWLEDGE_VECTOR_ENCODING=float32
```

| Extension | ORM bind | Encodings |
| --- | --- | --- |
| unset (default) | SQLite or PostgreSQL | No embeddings, model imports or vector tables required |
| `@sqlite` | `sqlite+aiosqlite` | `float32` (default), `int8` |
| `@postgres` | `postgresql+psycopg` | `float32` (default), `float16` (requires `halfvec`) |
| `your_package.store:Store` | provider-specific SQL | Install `[embedding]` and the provider; see [extension guide](docs/extensions.md) |

For PostgreSQL vector search, enable `CREATE EXTENSION vector;` in the target database. Installing an extra does not enable it. The `[all]` extra installs both backends and commands.

Without a vector extension, `check_model()` and the model field of `check_health()` return `None`. Search, rebuild and explicit index removal raise `VectorExtensionNotEnabledError`. Existing indexed bases remain readable; changes requiring vector writes or deletion are refused. To switch providers, stop writes and call `drop_index(slug)` for each indexed base with the old provider loaded. This preserves documents and chunks but removes all index versions and invalidates old retries. Reconfigure, restart and rebuild populated bases. To change only encoding, set the new encoding and run `rebuild_kb(slug, wait=True)`; existing indexes retain their stored encoding until activation. Compression is lossy.

## Optional commands

```dotenv
KNOWLEDGE_BUILTIN_PLUGINS=["management","backup","sync"]
KNOWLEDGE_BACKUP_INTERVAL=86400
KNOWLEDGE_BACKUP_KEEP=7
KNOWLEDGE_SYNC_INTERVAL=3600
KNOWLEDGE_SYNC_SOURCES=[{"kb":"support","path":"data/docs/support"}]
```

By default no commands or timers are registered. Select any subset. All `/kb` commands require NoneBot `SUPERUSERS` and follow the host command prefix. Quote text containing spaces. Replies go to the originating session; use a private session for sensitive data. Confirm destructive operations and archive restores with `YES` in the same session within 30 seconds.

| Plugin | Commands after `/kb` |
| --- | --- |
| `management` | `list`, `create <kb>`, `info <kb>`, `rename <kb> <name>`, `archive <kb>`, `restore <kb>`, `purge <kb>` |
| | `doc list <kb>`, `doc add <kb> <title> <text>`, `doc info/remove/chunks <kb> <id>` |
| | `search <kb> <query> [--top N]`, `index list/rebuild/drop <kb>`, `job list [kb]`, `job info/cancel/retry <id>`, `health`, `model` |
| `backup` | `backup create`, `backup list`, `backup info/restore/delete <archive-id>` |
| `sync` | `sync list`, `sync run <kb>`, `sync status <kb>` |

Intervals are seconds, default `0` (manual only). Each timer waits one interval before the first run and between runs. Backups live in the localstore data directory under `knowledge/backups`. Use generated IDs, not paths. Only automatic archives are rotated (default: retain 7). Restore rejects existing slugs.

Configure one trusted directory per existing active base. Sync recursively reads UTF-8 `.txt` and `.md` files in 512-character chunks, ignores links and records a relative `sync://` URI, directory fingerprint and SHA-256 digest. It skips unchanged files, refuses foreign URI collisions and never deletes documents. A failed run may have committed earlier files; rerun after correcting the source. Status is process-local.

## Local embedding model (vector mode only)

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

## Database setup and upgrades

Apply the schema migrations with `nb orm upgrade` before starting the bot. Back up an existing
database first: migration `7f3a91c04d18` pins every index to the single model, drops all stored
vectors and index versions, and renames the index tables. Rebuild every knowledge base with
`rebuild_kb` afterwards. SQLite revision `58ab1c57d624` prevents reuse of document IDs after
upgrade. It preserves existing rows and vectors, but cannot recover previously deleted IDs.
Allow temporary disk space for copies of the document, chunk and index entry tables.

Revision `19d493ad632b` preserves live float32 indexes, records their provider, and replaces job JSON with `done_docs` and `total_docs`. It does not retain per-document progress arrays. Keep a pre-upgrade database backup for rollback. Migrating legacy sqlite-vec tables requires the native extension even if you plan to disable it afterwards.

Run only **one bot process per knowledge database**. Startup resumes unfinished jobs and
assumes the previous process has stopped. Multiple schedulers sharing a database are unsupported.

## Python API

The search step in this example requires a configured vector extension and cached model.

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
| Indexes and jobs | `rebuild_kb`, `drop_index`, `list_index_versions`, `get_job`, `list_jobs`, `retry_job`, `cancel_job` |
| Diagnostics and backup | `check_health`, `check_model`, `export_archive`, `import_archive` |

Each hit includes the stored text, source references within its document, a chunk ID, and the similarity score. `search` returns the bases it queried in `searched_kbs` and the bases without an active index in `skipped_kbs`. Knowledge base deletion archives the base by default. Pass `purge=True` for permanent deletion. Catch `KnowledgeError` to inspect a domain failure's `code` and `params`.

In vector mode, document writes encode once outside the transaction and apply to the current index under a
knowledge-base lock. Concurrent replacements take effect in commit order. Only an empty base
can initialize its index on the first write. If a populated base has lost its index, run
`rebuild_kb` before adding or replacing chunks. A search with no eligible targets skips inference.
`add_document(..., replace=False)` rejects an existing source URI instead of replacing it.
`update_document(..., expected_version=doc.doc_version)` rejects concurrent changes since the read.
`remove_document` returns `None` on success and raises `DocumentNotFoundError` for a missing ID.

A successful `cancel_job` commits cancellation and cleans up the target before returning.
Interrupted rebuilds resume from missing index entries, not the progress report. `JobInfo` reports `done_docs` and `total_docs` directly.

## Language

The plugin registers `zh-CN` and `en-US` messages under `nbp-knowledge` with `tarina.lang`.
The host chooses the process-wide language, for example `lang.select("en-US")` after
`from tarina.lang import lang`. Do not switch it per request in concurrent handlers.
The catalog declares `zh-CN` as the fallback. Plugin metadata is rendered at load time;
errors, diagnostics and logs use the language selected when they are created. Stored job
errors are not translated again. Branch on exception types or `KnowledgeError.code`, not
message text. Diagnostic `reason` values may contain localized or third-party text.

When adding messages, update `.template.json` and both catalogs in `src/knowledge/i18n`.
Run `python -m tarina.lang schema` and `python -m tarina.lang model` in that directory.

## Backups

Pass a filesystem path to `export_archive` or `import_archive`. Both return the counts of
knowledge bases and documents. The archive contains active and archived bases, their metadata,
and the stored documents and ordered chunks. Import rejects existing slugs and rebuilds vectors
only if vector mode is enabled. All imported bases and indexes are committed together, so a failed import
can be retried after its cause is fixed. Export writes one base at a time to a temporary file
beside the destination, then replaces it atomically. Import validates the full JSON archive in
memory and stages embeddings in a temporary file before opening the write transaction.
In vector mode allow approximately 4 KiB of temporary disk space per chunk for the staged vectors.

See [the design document](docs/design.md) for the storage and indexing contracts.
