# `nonebot-plugin-knowledge` 架构与工程实施方案（v2.2）

## 1. 插件定位与核心工程约束

`nonebot-plugin-knowledge` 是一个基于 NoneBot2（`>=2.3.0`）的**跨适配器多知识库管理与混合检索插件**。

1. **源码零中文与独立多语言配置（i18n 解耦）**：
   - **所有 `.py` 源码文件严禁出现任何中文字符**（包括变量/函数命名、注释、Docstring、异常默认消息、`PluginMetadata`、命令解析器 `help` 文案、日志文本及正则常量）。
   - 所有面向管理员/用户的提示文案、命令帮助、命令本地化别名及错误模板统一抽离至独立的语言包目录 `nonebot_plugin_knowledge/locales/`（内置 `en.json` 与 `zh-CN.json`，采用 `importlib.resources` 加载），并支持通过配置目录或 `KNOWLEDGE_LOCALE_DIR` 挂载外部语言文件覆盖或扩展新语种。
2. **聚焦 NoneBot2 Command 命令交互与跨插件调用（暂不提供 HTTP 路由）**：
   - **不挂载 `@app.post` 等 FastAPI / HTTP Web 路由**。
   - 优先完整支持 NoneBot2 原生命令体系（`on_shell_command("kb", ...)` + `ArgumentParser` + `SUPERUSER`），仅依赖 `nonebot` 核心与 `nonebot.adapters` 抽象基类，在 QQ、钉钉、飞书、Console 等任意适配器下通用。
   - 不包含 `ask` 大模型生成逻辑；其他 NoneBot2 插件通过 `require("nonebot_plugin_knowledge")` 调用异步 Python 接口。
3. **极简且开放的配置（仅配“数据库”与“向量模型”，不写死提供方）**：
   - 宿主单一 `.env` 必选配置仅两项：**数据库连接**（SQLite 或 PostgreSQL 二选一）与**向量模型**（单模型 `KNOWLEDGE_EMBEDDER` 或多模型池 `KNOWLEDGE_EMBEDDERS`；语言项 `KNOWLEDGE_LOCALE` 可选，默认 `"zh-CN"`）。
   - 采用**开放式 `EmbedderConfig`（`extra="allow"`）+ 可插拔 `EmbedderRegistry`**：支持可选 `api_key`、自动探测向量维度 `dimensions`、透传 `headers` 与 `options` 扩展参数，并开放 `register_embedder_provider()`。
4. **原生多知识库（Multi-KB）隔离与联合检索**：
   - 支持创建任意多个隔离的知识库（`slug` 唯一标识），每库独立维护描述、`metadata` 标签、分块上限、绑定模型、`IndexVersion` 版本链与库级写锁；支持单库检索与跨多库联合 RRF 混合检索。

> **假设点标注**：
> - **假设 1**：运行环境为 Python `>=3.10,<3.13`，NoneBot2 `>=2.3.0`，`nonebot-plugin-orm >=0.7.5`。
> - **假设 2**：默认激活语言 `knowledge_locale` 设为 `"zh-CN"`，回退基准语言为 `"en"`（任何缺失词条自动回退至 `en.json`，保证永不抛出 KeyError）。
> - **假设 3**：全文检索预处理直接通过标准库 `unicodedata.normalize("NFKC", ...)`、`str.isalnum()` 与 `jieba.Tokenizer` 完成多语种分词，不写任何硬编码字符集魔数正则。

---

## 2. 总体架构与包目录结构

```mermaid
flowchart TB
    subgraph Entry["NoneBot2 接入层（无 HTTP 路由，源码纯英文）"]
        Cmd["commands.py: /kb Shell 命令响应器 (文案全部经 i18n.t 渲染)"]
        I18N["i18n.py + locales/*.json: en.json / zh-CN.json / 外部自定义语言包"]
        PluginCall["其他 NoneBot2 插件: require('nonebot_plugin_knowledge')"]
    end

    subgraph Engine["多知识库核心业务层"]
        Service["service.py: 多库管理 / 文档增删查 / 同模型查询合并编码 / 全局 RRF 混合检索"]
        Ingest["ingest.py: MD / TXT / DOCX / PDF 解析 + 章节/页码追踪 + Token 分块与分词"]
        Jobs["jobs.py: 按 kb_id 独立写锁 + Checkpoint 断点恢复 + 事务内原子切换索引"]
        EmbReg["embeddings/: 开放式 EmbedderRegistry (openai_compatible / ollama / local)"]
    end

    subgraph Storage["双后端存储层 (nonebot-plugin-orm + Alembic)"]
        ORM["storage/models.py: KnowledgeBase / Document / IndexVersion / Chunk / Job"]
        SQLite["storage/sqlite.py: FTS5 + sqlite-vec (每索引版本独立 vec0 虚拟表)"]
        PG["storage/postgres.py: tsvector(GIN) + pgvector (精确检索 / 局部 HNSW)"]
    end

    Cmd <--> I18N
    Cmd --> Service
    PluginCall --> Service
    Service --> Jobs & Ingest & EmbReg & ORM
    Jobs --> Ingest --> EmbReg
    Jobs --> ORM
    ORM --> SQLite & PG
```

### 2.1 目录规划

```text
nonebot-plugin-knowledge/
├── pyproject.toml                        # Package metadata (src layout), ruff/pyright/pytest config
├── README.md
├── LICENSE
├── docs/
│   └── design.md
├── src/
│   └── nonebot_plugin_knowledge/
│       ├── __init__.py                   # require(), PluginMetadata via i18n, re-export service functions
│       ├── py.typed                      # PEP 561 typing marker
│       ├── config.py                     # Pydantic config models
│       ├── i18n.py                       # Locale loader, fallback chain, t() & t_list() helpers
│       ├── locales/                      # Standalone multi-language resource files
│       │   ├── en.json                   # Base fallback locale (100% key coverage)
│       │   └── zh-CN.json                # Simplified Chinese locale
│       ├── lifecycle.py                  # Driver startup/shutdown hooks
│       ├── schemas.py                    # DTOs (KBInfo, DocumentInfo, ChunkHit, SearchResult, JobInfo)
│       ├── exceptions.py                 # Structured domain exceptions (error_code + params)
│       ├── commands.py                   # /kb shell command parser & localized output formatter
│       ├── service.py                    # Core multi-KB CRUD, document ops, RRF hybrid search
│       ├── ingest.py                     # Document parsers, token chunker, FTS tokenizer
│       ├── jobs.py                       # Per-KB job runner, checkpoint recovery, atomic index swap
│       ├── embeddings/
│       │   ├── base.py                   # Embedder protocol, EmbedderRegistry, dimension probe & validation
│       │   ├── openai_compat.py          # OpenAI-compatible /embeddings client
│       │   ├── ollama.py                 # Ollama /api/embed batch client
│       │   └── local_st.py               # Sentence-Transformers local runner
│       ├── storage/
│       │   ├── models.py                 # 5 SQLAlchemy ORM models inheriting nonebot_plugin_orm.Model
│       │   ├── base.py                   # StorageBackend protocol & multi-bind SQL executor
│       │   ├── sqlite.py                 # aiosqlite + FTS5 + sqlite-vec backend
│       │   └── postgres.py               # psycopg + tsvector(GIN) + pgvector backend
│       └── migrations/                   # Alembic migration scripts managed via nb orm
└── tests/
```

---

## 3. 独立多语言（i18n）设计与配置方案

### 3.1 多语言资源分层与回退链

1. **资源格式**：使用标准 UTF-8 JSON（扁平点号键或嵌套对象在加载时展平为点号键，如 `"cmd.create.help"`、`"reply.kb.created"`、`"error.kb_not_found"`），零第三方 i18n 库依赖。
2. **三级覆盖优先级**（由高到低）：
   - 用户外部语言目录：若配置了 `KNOWLEDGE_LOCALE_DIR` 或在 `nonebot-plugin-localstore` 的 `get_plugin_config_dir() / "locales"` 下放置了同名 `<locale>.json`，优先合并覆盖内置词条（方便宿主微调提示词或新增 `ja.json` / `zh-TW.json`）；
   - 插件内置目标语言包：`nonebot_plugin_knowledge/locales/<locale>.json`；
   - 插件内置基准语言包：`nonebot_plugin_knowledge/locales/en.json`（兜底回退）。
3. **结构化异常与表现层翻译分离**：
   - 业务层抛出的 `KnowledgeError` 只携带英文机器码 `code`（如 `"kb_not_found"`）与上下文字典 `params`（如 `{"slug": "it"}`），默认 `__str__` 为纯英文；
   - `commands.py` 捕获异常时调用 `i18n.t(f"error.{exc.code}", **exc.params)` 渲染为目标语言文本。

### 3.2 `i18n.py` 核心实现（纯英文源码）

```python
import json
from importlib import resources
from pathlib import Path
from typing import Any

_BASE_LOCALE = "en"


class I18nManager:
    def __init__(self, default_locale: str = "zh-CN", custom_dir: Path | None = None) -> None:
        self._default_locale = default_locale
        self._custom_dir = custom_dir
        self._catalogs: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        self._catalogs.clear()
        pkg_root = resources.files("nonebot_plugin_knowledge.locales")
        for item in pkg_root.iterdir():
            if item.name.endswith(".json"):
                lang = item.name[:-5]
                data = json.loads(item.read_text(encoding="utf-8"))
                self._catalogs[lang] = self._flatten(data)

        if self._custom_dir and self._custom_dir.is_dir():
            for path in self._custom_dir.glob("*.json"):
                lang = path.stem
                override = self._flatten(json.loads(path.read_text(encoding="utf-8")))
                self._catalogs.setdefault(lang, {}).update(override)

    @staticmethod
    def _flatten(node: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for key, value in node.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flat.update(I18nManager._flatten(value, full_key))
            else:
                flat[full_key] = value
        return flat

    def resolve(self, key: str, *, locale: str | None = None) -> Any:
        lang = locale or self._default_locale
        if lang in self._catalogs and key in self._catalogs[lang]:
            return self._catalogs[lang][key]
        if key in self._catalogs.get(_BASE_LOCALE, {}):
            return self._catalogs[_BASE_LOCALE][key]
        return key

    def t(self, key: str, *, locale: str | None = None, **kwargs: Any) -> str:
        template = self.resolve(key, locale=locale)
        if not isinstance(template, str):
            return str(template)
        return template.format(**kwargs) if kwargs else template

    def t_list(self, key: str, *, locale: str | None = None) -> list[str]:
        val = self.resolve(key, locale=locale)
        return [str(x) for x in val] if isinstance(val, list) else []
```

### 3.3 语言包文件示例（`locales/en.json` 与 `locales/zh-CN.json`）

**`nonebot_plugin_knowledge/locales/en.json`**
```json
{
  "plugin": {
    "name": "Knowledge Base Engine",
    "description": "Multi-knowledge-base management and hybrid retrieval plugin for NoneBot2",
    "usage": "Use /kb --help to manage knowledge bases, documents, indexes, and search."
  },
  "cmd": {
    "kb": {
      "aliases": [],
      "desc": "Manage multiple knowledge bases and run hybrid search"
    },
    "list": { "help": "List knowledge bases" },
    "create": { "help": "Create a new knowledge base" },
    "add": { "help": "Add a document from local path, URL, or message attachment" },
    "search": { "help": "Search across one or multiple knowledge bases" },
    "reindex": { "help": "Rebuild index or switch embedding model in background" }
  },
  "reply": {
    "kb_created": "Knowledge base '{slug}' created (embedder: {embedder}).",
    "doc_added": "Document #{doc_id} '{title}' indexed ({chunks} chunks).",
    "job_queued": "Background job '{job_id}' ({job_type}) queued for '{slug}'.",
    "search_degraded": "[Notice] Vector service unavailable for [{kbs}]; degraded to keyword search.",
    "search_empty": "No matching chunks found."
  },
  "error": {
    "kb_not_found": "Knowledge base '{slug}' does not exist.",
    "kb_already_exists": "Knowledge base '{slug}' already exists.",
    "job_conflict": "Knowledge base '{slug}' already has an active indexing job '{job_id}'.",
    "empty_document": "No extractable text found in '{title}'."
  }
}
```

**`nonebot_plugin_knowledge/locales/zh-CN.json`**
```json
{
  "plugin": {
    "name": "多知识库检索引擎",
    "description": "面向 NoneBot2 的多知识库隔离管理与双后端混合检索插件",
    "usage": "发送 /kb --help 查看知识库创建、文档导入、索引重建与检索命令说明。"
  },
  "cmd": {
    "kb": {
      "aliases": ["知识库"],
      "desc": "多知识库管理与混合检索命令"
    },
    "list": { "help": "查看知识库列表" },
    "create": { "help": "创建新知识库" },
    "add": { "help": "从本地路径、URL 或消息文件段导入文档" },
    "search": { "help": "在单个或多个知识库中执行检索" },
    "reindex": { "help": "后台重建索引或切换向量模型" }
  },
  "reply": {
    "kb_created": "已创建知识库 '{slug}'（向量配置：{embedder}）。",
    "doc_added": "文档 #{doc_id}《{title}》已完成索引（共 {chunks} 个切片）。",
    "job_queued": "已为知识库 '{slug}' 创建后台任务 '{job_id}'（类型：{job_type}）。",
    "search_degraded": "[提示] 知识库 [{kbs}] 在线向量服务暂不可用，本次已降级为关键词检索。",
    "search_empty": "未检索到匹配的文档片段。"
  },
  "error": {
    "kb_not_found": "知识库 '{slug}' 不存在。",
    "kb_already_exists": "知识库 '{slug}' 已存在。",
    "job_conflict": "知识库 '{slug}' 当前已有运行中的索引任务 '{job_id}'。",
    "empty_document": "文档《{title}》未提取到有效文本层内容。"
  }
}
```

---

## 4. 极简配置文件规范（宿主唯一 `.env`）与 `config.py`

### 4.1 宿主 `.env` 示例

```dotenv
SUPERUSERS=["10001"]
COMMAND_START=["/"]

# 1. Database bind (choose SQLite OR PostgreSQL)
SQLALCHEMY_BINDS='{"nonebot_plugin_knowledge": "sqlite+aiosqlite:///data/knowledge.sqlite3"}'

# 2. Embedding model config (or KNOWLEDGE_EMBEDDERS for multiple named models)
KNOWLEDGE_EMBEDDER='{
  "provider": "openai_compatible",
  "base_url": "https://api.example.com/v1",
  "api_key": "SERIAL_API_KEY",
  "model": "BAAI/bge-m3"
}'

# Optional: switch UI/command language ("zh-CN" by default, or "en")
# KNOWLEDGE_LOCALE="zh-CN"
```

### 4.2 `config.py`（纯英文源码）

```python
from pathlib import Path
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class EmbedderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = "openai_compatible"
    model: str
    base_url: str | None = None
    api_key: SecretStr | None = None
    dimensions: int | None = Field(default=None, gt=0)
    query_prefix: str = ""
    doc_prefix: str = ""
    normalize: bool = True
    batch_size: int = Field(default=32, ge=1, le=1024)
    chunk_max_tokens: int = Field(default=500, ge=64, le=8192)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=2048)
    timeout: float = Field(default=30.0, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    knowledge_embedder: EmbedderConfig | None = None
    knowledge_embedders: dict[str, EmbedderConfig] = Field(default_factory=dict)
    knowledge_default_embedder: str | None = None
    knowledge_locale: str = "zh-CN"
    knowledge_locale_dir: Path | None = None

    @model_validator(mode="after")
    def _normalize_profiles(self) -> "Config":
        profiles = dict(self.knowledge_embedders)
        if self.knowledge_embedder is not None and "default" not in profiles:
            profiles["default"] = self.knowledge_embedder
        if not profiles:
            raise ValueError(
                "Either KNOWLEDGE_EMBEDDER or KNOWLEDGE_EMBEDDERS must be configured"
            )

        default_key = self.knowledge_default_embedder or (
            "default" if "default" in profiles else next(iter(profiles))
        )
        if default_key not in profiles:
            raise ValueError(
                f"KNOWLEDGE_DEFAULT_EMBEDDER='{default_key}' is not defined in embedders"
            )

        self.knowledge_embedders = profiles
        self.knowledge_default_embedder = default_key
        return self
```

---

## 5. NoneBot2 Command 命令层与插件入口实现（纯英文源码）

### 5.1 `__init__.py`（纯英文源码）

```python
from nonebot import get_driver, get_plugin_config, require
from nonebot.plugin import PluginMetadata

require("nonebot_plugin_orm")
require("nonebot_plugin_localstore")

import nonebot_plugin_localstore as store

from .config import Config, EmbedderConfig
from .i18n import I18nManager

plugin_config = get_plugin_config(Config)
locale_dir = plugin_config.knowledge_locale_dir or (store.get_plugin_config_dir() / "locales")
i18n = I18nManager(default_locale=plugin_config.knowledge_locale, custom_dir=locale_dir)

__plugin_meta__ = PluginMetadata(
    name=i18n.t("plugin.name"),
    description=i18n.t("plugin.description"),
    usage=i18n.t("plugin.usage"),
    type="application",
    homepage="https://github.com/your-org/nonebot-plugin-knowledge",
    config=Config,
    supported_adapters=None,
)

from . import commands as _commands  # noqa: E402, F401
from .embeddings.base import register_embedder_provider  # noqa: E402
from .ingest import register_document_parser  # noqa: E402
from .lifecycle import register_lifecycle  # noqa: E402
from .schemas import ChunkHit, ChunkInfo, DocumentInfo, JobInfo, KBInfo, SearchResult  # noqa: E402
from .service import (  # noqa: E402
    add_document,
    cancel_job,
    create_kb,
    delete_kb,
    get_chunk_window,
    get_document,
    get_job,
    get_kb,
    list_documents,
    list_jobs,
    list_kbs,
    reindex_kb,
    remove_document,
    retry_job,
    search,
    sync_kb_directory,
    update_document,
    update_kb,
)

register_lifecycle(get_driver(), plugin_config)
```

### 5.2 `exceptions.py` 与 `commands.py`（纯英文源码 + `i18n` 驱动）

```python
# nonebot_plugin_knowledge/exceptions.py
from typing import Any


class KnowledgeError(Exception):
    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None, **params: Any) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.params = params


class KBNotFoundError(KnowledgeError):
    code = "kb_not_found"

    def __init__(self, slug: str) -> None:
        super().__init__(f"Knowledge base '{slug}' not found", slug=slug)
```

```python
# nonebot_plugin_knowledge/commands.py
from typing import Annotated
from nonebot import on_shell_command
from nonebot.adapters import Event
from nonebot.exception import MatcherException, ParserExit
from nonebot.matcher import Matcher
from nonebot.params import ShellCommandArgs
from nonebot.permission import SUPERUSER
from nonebot.rule import ArgumentParser, Namespace

from . import i18n
from .exceptions import KnowledgeError

kb_parser = ArgumentParser("kb", description=i18n.t("cmd.kb.desc"))
sub = kb_parser.add_subparsers(dest="subcommand")

p_list = sub.add_parser("list", help=i18n.t("cmd.list.help"))
p_list.add_argument("--all", action="store_true", help=i18n.t("cmd.list.arg_all"))

p_create = sub.add_parser("create", help=i18n.t("cmd.create.help"))
p_create.add_argument("slug", help=i18n.t("cmd.arg.slug"))
p_create.add_argument("--name", default=None, help=i18n.t("cmd.create.arg_name"))
p_create.add_argument("--desc", default="", help=i18n.t("cmd.create.arg_desc"))
p_create.add_argument("--embedder", default=None, help=i18n.t("cmd.arg.embedder"))
p_create.add_argument("--chunk-tokens", type=int, default=None, help=i18n.t("cmd.arg.chunk_tokens"))
p_create.add_argument("--sync-dir", default=None, help=i18n.t("cmd.arg.sync_dir"))

p_add = sub.add_parser("add", help=i18n.t("cmd.add.help"))
p_add.add_argument("slug", help=i18n.t("cmd.arg.slug"))
p_add.add_argument("source", nargs="?", default=None, help=i18n.t("cmd.add.arg_source"))
p_add.add_argument("--title", default=None, help=i18n.t("cmd.add.arg_title"))

p_search = sub.add_parser("search", help=i18n.t("cmd.search.help"))
p_search.add_argument("kbs", help=i18n.t("cmd.search.arg_kbs"))
p_search.add_argument("query", nargs="+", help=i18n.t("cmd.search.arg_query"))
p_search.add_argument("--top-k", type=int, default=5, help=i18n.t("cmd.search.arg_top_k"))
p_search.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")

p_reindex = sub.add_parser("reindex", help=i18n.t("cmd.reindex.help"))
p_reindex.add_argument("slug", help=i18n.t("cmd.arg.slug"))
p_reindex.add_argument("--embedder", default=None, help=i18n.t("cmd.arg.embedder"))
# Remaining subcommands (info, update, delete, docs, add-text, replace, remove, sync, status, jobs, job, retry, cancel, models, check) follow the exact same pattern.

kb_cmd = on_shell_command(
    "kb",
    aliases=set(i18n.t_list("cmd.kb.aliases")),
    parser=kb_parser,
    permission=SUPERUSER,
    priority=5,
    block=True,
)


@kb_cmd.handle()
async def handle_parse_exit(
    matcher: Matcher,
    err: Annotated[ParserExit, ShellCommandArgs()],
) -> None:
    await matcher.finish(err.message)


@kb_cmd.handle()
async def handle_kb_exec(
    event: Event,
    matcher: Matcher,
    ns: Annotated[Namespace, ShellCommandArgs()],
) -> None:
    if not ns.subcommand:
        await matcher.finish(kb_parser.format_help())
    try:
        output = await dispatch_subcommand(ns, event)
    except MatcherException:
        raise
    except KnowledgeError as exc:
        await matcher.finish(i18n.t(f"error.{exc.code}", **exc.params))
    await matcher.finish(output)
```

---

## 6. 多知识库数据模型、双后端检索与交付计划

### 6.1 核心存储与检索机制汇总
- **5 张 ORM 核心表**：`KnowledgeBase`、`Document`、`IndexVersion`、`Chunk`、`Job`（继承 `nonebot_plugin_orm.Model`，原始 `text()` 查询统一携带 `bind_arguments={"mapper": KnowledgeBase}`）。
- **双后端物理隔离**：
  - **SQLite (`sqlite+aiosqlite`)**：`FTS5` 全文检索 + 每 `IndexVersion` 独立 `kb_vec_v{ver_id} USING vec0(..., FLOAT[{dim}])` 虚拟表精确余弦检索。
  - **PostgreSQL (`postgresql+psycopg`)**：`tsvector + GIN` 全文检索 + `pgvector` 按 `(kb_id, index_version_id)` 精确余弦检索（大库后续演进支持建立 `WHERE index_version_id = {ver_id}` 的局部表达式 HNSW 索引）。
- **跨多库联合混合检索**：目标多库使用同一向量模型时合并为单次查询编码；在线向量故障时自动降级为关键词检索并由 `i18n.t("reply.search_degraded", ...)` 输出提示；两路候选按 RRF 公式融合去重：
  $$\text{score}(c) = \frac{1}{60 + \text{rank}_{\text{vec}}(c)} + \frac{1}{60 + \text{rank}_{\text{kw}}(c)}$$
- **全文检索多语种统一分词（`ingest.py`，无硬编码字符区间正则）**：
  ```python
  import unicodedata
  import jieba

  _fts_tokenizer = jieba.Tokenizer()


  def segment_for_fts(text: str) -> str:
      normalized = unicodedata.normalize("NFKC", text).casefold()
      tokens = (tok.strip() for tok in _fts_tokenizer.lcut_for_search(normalized))
      return " ".join(tok for tok in tokens if tok and any(ch.isalnum() for ch in tok))
  ```
- **CI 编码规范卡点**：在单元测试中直接对 `nonebot_plugin_knowledge/**/*.py` 执行标准 `content.isascii()` 断言，并校验 `zh-CN.json` 与 `en.json` 的键集合 100% 对齐。

### 6.2 三阶段交付计划
1. **第一阶段（存储底座 + 独立 i18n 语言包 + 开放向量层 + 基础 `/kb` 命令）**：
   - 完成 `i18n.py` 与 `locales/{en,zh-CN}.json`、`config.py`、5 张 ORM 表与迁移、SQLite/PostgreSQL 双后端、`EmbedderRegistry`、文档解析切分，以及 `/kb create/list/info/update/delete/add/add-text/docs/remove/search` 命令，加上 `.py` 零中文与 i18n 键对齐自动化测试。
2. **第二阶段（库级后台任务 + 目录同步 + 无感换模型命令）**：
   - 完成按 `kb_id` 隔离的 `JobRunner`、`checkpoint_json` 重启断点恢复、事务内 `doc_revision` 校验与原子 `IndexVersion` 切换、在线向量降级，打通 `/kb sync/replace/reindex/status/jobs/job/retry/cancel/models/check` 命令。
3. **第三阶段（跨插件扩展接口与双后端全链路验收）**：
   - 完善 `service.py` 跨插件调用体验（`get_chunk_window`、`register_embedder_provider`、`register_document_parser`）及 `/kb export`、`/kb import` 备份恢复子命令，完成 SQLite 与 PostgreSQL 双后端完整回归验收。
