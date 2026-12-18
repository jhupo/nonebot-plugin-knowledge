from typing import Any

from .i18n import Lang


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
        super().__init__(Lang.nbp_knowledge.error.kb_not_found(slug=slug), slug=slug)


class KBAlreadyExistsError(KnowledgeError):
    code = "kb_already_exists"

    def __init__(self, slug: str) -> None:
        super().__init__(Lang.nbp_knowledge.error.kb_already_exists(slug=slug), slug=slug)


class KBArchivedError(KnowledgeError):
    code = "kb_archived"

    def __init__(self, slug: str) -> None:
        super().__init__(Lang.nbp_knowledge.error.kb_archived(slug=slug), slug=slug)


class DocumentNotFoundError(KnowledgeError):
    code = "doc_not_found"

    def __init__(self, slug: str, doc_id: int) -> None:
        super().__init__(
            Lang.nbp_knowledge.error.doc_not_found(doc_id=doc_id, slug=slug),
            slug=slug,
            doc_id=doc_id,
        )


class EmptyDocumentError(KnowledgeError):
    code = "empty_document"

    def __init__(self, title: str) -> None:
        super().__init__(Lang.nbp_knowledge.error.empty_document(title=title), title=title)


class EmbedderUnavailableError(KnowledgeError):
    code = "embedder_unavailable"

    def __init__(self, profile: str, reason: str) -> None:
        super().__init__(
            Lang.nbp_knowledge.error.embedder_unavailable(profile=profile, reason=reason),
            profile=profile,
            reason=reason,
        )


class EmbeddingValidationError(KnowledgeError):
    code = "embedding_invalid"

    def __init__(self, reason: str) -> None:
        super().__init__(Lang.nbp_knowledge.error.embedding_invalid(reason=reason), reason=reason)


class JobConflictError(KnowledgeError):
    code = "job_conflict"

    def __init__(self, slug: str, job_id: str) -> None:
        super().__init__(
            Lang.nbp_knowledge.error.job_conflict(slug=slug, job_id=job_id),
            slug=slug,
            job_id=job_id,
        )


class JobNotFoundError(KnowledgeError):
    code = "job_not_found"

    def __init__(self, job_id: str) -> None:
        super().__init__(Lang.nbp_knowledge.error.job_not_found(job_id=job_id), job_id=job_id)


class InvalidOperationError(KnowledgeError):
    code = "invalid_operation"

    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


class StorageCapabilityError(KnowledgeError):
    code = "storage_capability"

    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


class VectorExtensionNotEnabledError(KnowledgeError):
    code = "vector_extension_not_enabled"

    def __init__(self) -> None:
        super().__init__(Lang.nbp_knowledge.vector.disabled())
