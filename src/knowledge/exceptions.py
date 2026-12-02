from typing import Any


class KnowledgeError(Exception):
    """Base structured exception for knowledge base operations."""

    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None, **params: Any) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.params: dict[str, Any] = params


class KBNotFoundError(KnowledgeError):
    code = "kb_not_found"

    def __init__(self, slug: str) -> None:
        super().__init__(f"Knowledge base '{slug}' not found", slug=slug)


class KBAlreadyExistsError(KnowledgeError):
    code = "kb_already_exists"

    def __init__(self, slug: str) -> None:
        super().__init__(f"Knowledge base '{slug}' already exists", slug=slug)


class KBArchivedError(KnowledgeError):
    code = "kb_archived"

    def __init__(self, slug: str) -> None:
        super().__init__(f"Knowledge base '{slug}' is archived", slug=slug)


class DocumentNotFoundError(KnowledgeError):
    code = "doc_not_found"

    def __init__(self, slug: str, doc_id: int) -> None:
        super().__init__(
            f"Document #{doc_id} not found in knowledge base '{slug}'",
            slug=slug,
            doc_id=doc_id,
        )


class EmptyDocumentError(KnowledgeError):
    code = "empty_document"

    def __init__(self, title: str) -> None:
        super().__init__(f"No extractable text found in '{title}'", title=title)


class UnsupportedFormatError(KnowledgeError):
    code = "unsupported_format"

    def __init__(self, ext: str) -> None:
        super().__init__(f"Unsupported document format: '{ext}'", ext=ext)


class EmbedderConfigError(KnowledgeError):
    code = "embedder_not_found"

    def __init__(self, profile: str) -> None:
        super().__init__(f"Embedder profile '{profile}' is not configured", profile=profile)


class EmbedderUnavailableError(KnowledgeError):
    code = "embedder_unavailable"

    def __init__(self, profile: str, reason: str) -> None:
        super().__init__(
            f"Embedder '{profile}' is unavailable: {reason}",
            profile=profile,
            reason=reason,
        )


class EmbeddingValidationError(KnowledgeError):
    code = "embedding_invalid"

    def __init__(self, reason: str) -> None:
        super().__init__(f"Embedding validation failed: {reason}", reason=reason)


class JobConflictError(KnowledgeError):
    code = "job_conflict"

    def __init__(self, slug: str, job_id: str) -> None:
        super().__init__(
            f"Knowledge base '{slug}' already has an active job '{job_id}'",
            slug=slug,
            job_id=job_id,
        )


class JobNotFoundError(KnowledgeError):
    code = "job_not_found"

    def __init__(self, job_id: str) -> None:
        super().__init__(f"Job '{job_id}' not found", job_id=job_id)


class InvalidOperationError(KnowledgeError):
    code = "invalid_operation"

    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


class StorageCapabilityError(KnowledgeError):
    code = "storage_capability"

    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


class PermissionDeniedError(KnowledgeError):
    code = "permission_denied"

    def __init__(self, subcommand: str, required_role: str) -> None:
        super().__init__(
            f"Permission denied for '{subcommand}' (requires '{required_role}')",
            subcommand=subcommand,
            role=required_role,
        )
