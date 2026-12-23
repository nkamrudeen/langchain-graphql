"""Shared credential-free audit event dispatch with fail-open and fail-closed containment."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import AuditEvent, AuditHook

_LOGGER = logging.getLogger(__name__)


def make_audit_hook_failure_error() -> CanonicalError:
    """Create a redacted terminal CanonicalError for fail-closed audit hook failures."""
    return make_canonical_error(
        ErrorCode.AUDIT_HOOK_FAILURE,
        ErrorCategory.TERMINAL,
        "Audit hook execution failed under fail-closed audit mode.",
    )


def dispatch_audit_event(
    audit_hook: AuditHook | None,
    *,
    fail_closed_audit: bool,
    event_type: str,
    correlation_id: str | None = None,
    schema_fingerprint: str | None = None,
    operation_name: str | None = None,
    operation_type: str | None = None,
    query_fingerprint: str | None = None,
    error_codes: tuple[str, ...] = (),
    details: dict[str, Any] | None = None,
) -> CanonicalError | None:
    """Emit a credential-free AuditEvent and contain hook exceptions per fail-closed policy.

    Returns ``None`` when no hook is configured, when the hook succeeds, or when
    the hook fails under fail-open mode. Returns ``AUDIT_HOOK_FAILURE`` when the
    hook raises and ``fail_closed_audit`` is True.
    """
    if audit_hook is None:
        return None

    safe_operation_name = operation_name if isinstance(operation_name, str) else None
    event = AuditEvent(
        event_type=event_type,
        correlation_id=correlation_id,
        schema_fingerprint=schema_fingerprint,
        operation_name=safe_operation_name,
        operation_type=operation_type,
        query_fingerprint=query_fingerprint,
        error_codes=error_codes,
        details={} if details is None else dict(details),
        timestamp_utc=datetime.now(UTC),
    )

    try:
        audit_hook(event)
    except Exception:
        if fail_closed_audit:
            return make_audit_hook_failure_error()
        _LOGGER.warning("Audit hook failed in fail-open mode.")
        return None

    return None
