from typing import Literal

from arclet.alconna import Alconna, Args, CommandMeta, MultiVar, Option, Subcommand, store_true
from nonebot import require

require("nonebot_plugin_alconna")
require("uniperm")

from nonebot_plugin_alconna import on_alconna
from uniperm import register_node

from ..i18n import t

PERM_KB_READ = "knowledge.read"
PERM_KB_WRITE = "knowledge.write"
PERM_KB_ADMIN = "knowledge.admin"

register_node(PERM_KB_READ, description="Read and search knowledge bases", default="deny")
register_node(PERM_KB_WRITE, description="Add, update, remove, and sync documents", default="deny")
register_node(
    PERM_KB_ADMIN,
    description="Manage knowledge bases, reindexing, and backups",
    default="deny",
)

kb_alc = Alconna(
    "kb",
    Subcommand(
        "list",
        Option("--all", action=store_true, default=False, help_text=t("cmd.list.arg_all")),
        help_text=t("cmd.list.help"),
    ),
    Subcommand(
        "create",
        Args["slug", str],
        Option("--name", Args["name", str], help_text=t("cmd.create.arg_name")),
        Option("--desc", Args["desc", str], help_text=t("cmd.create.arg_desc")),
        Option("--embedder", Args["embedder", str], help_text=t("cmd.arg.embedder")),
        Option("--chunk-tokens", Args["chunk_tokens", int], help_text=t("cmd.arg.chunk_tokens")),
        Option(
            "--chunk-overlap",
            Args["chunk_overlap", int],
            help_text=t("cmd.arg.chunk_overlap"),
        ),
        Option("--delimiter", Args["delimiter", str], help_text=t("cmd.arg.delimiter")),
        Option("--sync-dir", Args["sync_dir", str], help_text=t("cmd.arg.sync_dir")),
        help_text=t("cmd.create.help"),
    ),
    Subcommand(
        "info",
        Args["slug", str],
        help_text=t("cmd.info.help"),
    ),
    Subcommand(
        "update",
        Args["slug", str],
        Option("--name", Args["name", str], help_text=t("cmd.update.arg_name")),
        Option("--desc", Args["desc", str], help_text=t("cmd.update.arg_desc")),
        Option("--chunk-tokens", Args["chunk_tokens", int], help_text=t("cmd.arg.chunk_tokens")),
        Option(
            "--chunk-overlap",
            Args["chunk_overlap", int],
            help_text=t("cmd.arg.chunk_overlap"),
        ),
        Option("--delimiter", Args["delimiter", str], help_text=t("cmd.arg.delimiter")),
        Option("--sync-dir", Args["sync_dir", str], help_text=t("cmd.arg.sync_dir")),
        help_text=t("cmd.update.help"),
    ),
    Subcommand(
        "delete",
        Args["slug", str],
        Option("--purge", action=store_true, default=False, help_text=t("cmd.delete.arg_purge")),
        help_text=t("cmd.delete.help"),
    ),
    Subcommand(
        "docs",
        Args["slug", str],
        Option("--limit", Args["limit", int], help_text=t("cmd.arg.limit")),
        Option("--offset", Args["offset", int], help_text=t("cmd.arg.offset")),
        help_text=t("cmd.docs.help"),
    ),
    Subcommand(
        "add",
        Args["slug", str]["source?", str],
        Option("--title", Args["title", str], help_text=t("cmd.arg.title")),
        Option("--delimiter", Args["delimiter", str], help_text=t("cmd.arg.delimiter")),
        help_text=t("cmd.add.help"),
    ),
    Subcommand(
        "add-text",
        Args["slug", str]["content", MultiVar(str)],
        Option("--title", Args["title", str], help_text=t("cmd.arg.title")),
        help_text=t("cmd.add_text.help"),
    ),
    Subcommand(
        "replace",
        Args["slug", str]["doc_id", int]["source?", str],
        Option("--title", Args["title", str], help_text=t("cmd.arg.title")),
        Option("--delimiter", Args["delimiter", str], help_text=t("cmd.arg.delimiter")),
        help_text=t("cmd.replace.help"),
    ),
    Subcommand(
        "remove",
        Args["slug", str]["doc_id", int],
        help_text=t("cmd.remove.help"),
    ),
    Subcommand(
        "sync",
        Args["slug", str],
        help_text=t("cmd.sync.help"),
    ),
    Subcommand(
        "search",
        Args["kbs", str]["query", MultiVar(str)],
        Option("--top-k", Args["top_k", int], help_text=t("cmd.search.arg_top_k")),
        Option(
            "--mode",
            Args["mode", Literal["hybrid", "vector", "keyword"]],
            help_text=t("cmd.search.arg_mode"),
        ),
        help_text=t("cmd.search.help"),
    ),
    Subcommand(
        "status",
        Args["slug", str],
        help_text=t("cmd.status.help"),
    ),
    Subcommand(
        "reindex",
        Args["slug", str],
        Option("--embedder", Args["embedder", str], help_text=t("cmd.arg.embedder")),
        help_text=t("cmd.reindex.help"),
    ),
    Subcommand(
        "jobs",
        Args["slug?", str],
        help_text=t("cmd.jobs.help"),
    ),
    Subcommand(
        "job",
        Args["job_id", str],
        help_text=t("cmd.job.help"),
    ),
    Subcommand(
        "retry",
        Args["job_id", str],
        help_text=t("cmd.retry.help"),
    ),
    Subcommand(
        "cancel",
        Args["job_id", str],
        help_text=t("cmd.cancel.help"),
    ),
    Subcommand(
        "models",
        help_text=t("cmd.models.help"),
    ),
    Subcommand(
        "check",
        Args["slug?", str],
        help_text=t("cmd.check.help"),
    ),
    Subcommand(
        "export",
        Args["output", str],
        help_text=t("cmd.export.help"),
    ),
    Subcommand(
        "import",
        Args["input_path", str],
        help_text=t("cmd.import.help"),
    ),
    meta=CommandMeta(
        description=t("cmd.kb.desc"),
        usage=t("plugin.usage"),
        example=t("cmd.kb.example"),
    ),
)

kb_cmd = on_alconna(
    kb_alc,
    use_cmd_start=True,
    auto_send_output=True,
    block=True,
    priority=5,
)
