"""Internal compatibility adapter between langchain-core RunnableConfig and gql_executor."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from langchain_graphql.gql_executor.models import ExecutionContext, ExecutionEnvelope
from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    make_canonical_error,
)

_FORBIDDEN_CONFIG_KEY_SUBSTRINGS: tuple[str, ...] = (
    "authorization",
    "token",
    "secret",
    "password",
    "api_key",
    "apikey",
    "cookie",
    "header",
    "credential",
)


def _is_forbidden_secret_key(key: str) -> bool:
    """Return True if a configurable key looks like a raw credential/secret container."""
    lowered = key.strip().lower()
    return any(marker in lowered for marker in _FORBIDDEN_CONFIG_KEY_SUBSTRINGS)


def translate_runnable_config(
    config: RunnableConfig | Mapping[str, Any] | None,
) -> tuple[ExecutionContext, CanonicalError | None]:
    """Translate LangChain RunnableConfig into framework-agnostic ExecutionContext.

    Accepts only opaque non-secret identifiers (`caller_id`, `tenant_id`,
    `correlation_id`, `deadline_monotonic`, and string `metadata` entries) from
    `config["configurable"]`. Rejects raw secret/token/header keys fail-closed.
    """
    if config is None:
        return ExecutionContext(), None

    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return ExecutionContext(), None

    for key in configurable:
        if isinstance(key, str) and _is_forbidden_secret_key(key):
            return (
                ExecutionContext(),
                make_canonical_error(
                    ErrorCode.AUTH_PROVIDER_ERROR,
                    ErrorCategory.TERMINAL,
                    "Raw credentials or auth headers must not be passed in RunnableConfig['configurable']; "
                    "pass opaque caller_id/tenant_id and resolve credentials in auth_header_provider.",
                ),
            )

    caller_id = configurable.get("caller_id")
    tenant_id = configurable.get("tenant_id")
    correlation_id = configurable.get("correlation_id")
    deadline_raw = configurable.get("deadline_monotonic")

    if caller_id is not None and not isinstance(caller_id, str):
        caller_id = str(caller_id)
    if tenant_id is not None and not isinstance(tenant_id, str):
        tenant_id = str(tenant_id)
    if correlation_id is not None and not isinstance(correlation_id, str):
        correlation_id = str(correlation_id)

    deadline_monotonic: float | None = None
    if deadline_raw is not None:
        if (
            isinstance(deadline_raw, bool)
            or not isinstance(deadline_raw, (int, float))
            or not math.isfinite(float(deadline_raw))
        ):
            return (
                ExecutionContext(),
                make_canonical_error(
                    ErrorCode.INVALID_NAVIGATION_ARGUMENT,
                    ErrorCategory.TERMINAL,
                    "RunnableConfig configurable 'deadline_monotonic' must be a finite number.",
                ),
            )
        deadline_monotonic = float(deadline_raw)

    metadata: dict[str, str] = {}
    raw_metadata = configurable.get("metadata")
    if isinstance(raw_metadata, Mapping):
        for meta_key, meta_val in raw_metadata.items():
            if not isinstance(meta_key, str) or _is_forbidden_secret_key(meta_key):
                return (
                    ExecutionContext(),
                    make_canonical_error(
                        ErrorCode.AUTH_PROVIDER_ERROR,
                        ErrorCategory.TERMINAL,
                        "Raw credentials must not be passed in RunnableConfig metadata.",
                    ),
                )
            if isinstance(meta_val, str):
                metadata[meta_key] = meta_val

    return (
        ExecutionContext(
            caller_id=caller_id,
            tenant_id=tenant_id,
            correlation_id=correlation_id,
            deadline_monotonic=deadline_monotonic,
            metadata=metadata,
        ),
        None,
    )


def format_envelope_content_and_artifact(
    envelope: ExecutionEnvelope,
) -> tuple[str, dict[str, Any]]:
    """Format an ExecutionEnvelope into clean JSON content and machine-readable artifact.

    Does NOT inject prompt-level text delimiters (owned by planner_controller_agent).
    """
    errors_list: list[dict[str, Any]] = []
    for canonical in envelope.canonical_errors:
        errors_list.append(canonical.model_dump(mode="json"))
    for gql_err in envelope.graphql_errors:
        errors_list.append(
            {
                "code": "GRAPHQL_EXECUTION_ERROR",
                "category": ErrorCategory.AGENT_CORRECTABLE,
                "message": gql_err.message,
                "locations": list(gql_err.locations),
                "path": list(gql_err.path),
                "extensions": gql_err.extensions,
            }
        )

    content_payload: dict[str, Any] = {
        "ok": envelope.ok,
        "untrusted_data": envelope.data,
        "errors": errors_list,
        "truncated": envelope.truncated,
    }
    content_json = json.dumps(
        content_payload, separators=(",", ":"), ensure_ascii=False
    )

    artifact: dict[str, Any] = {
        "ok": envelope.ok,
        "schema_fingerprint": envelope.schema_fingerprint,
        "query_fingerprint": envelope.query_fingerprint,
        "operation_name": envelope.operation_name,
        "operation_type": envelope.operation_type,
        "http_status": envelope.http_status,
        "latency_ms": envelope.latency_ms,
        "mutation_dispatched": envelope.mutation_dispatched,
        "truncated": envelope.truncated,
        "canonical_error_codes": [e.code for e in envelope.canonical_errors],
        "canonical_error_categories": [e.category for e in envelope.canonical_errors],
        "has_graphql_errors": len(envelope.graphql_errors) > 0,
        "schema_version": envelope.schema_version,
    }
    return content_json, artifact


def format_error_content_and_artifact(
    error: CanonicalError,
    *,
    schema_fingerprint: str,
) -> tuple[str, dict[str, Any]]:
    """Build clean JSON content + artifact tuple for a single CanonicalError."""
    content_payload = {
        "ok": False,
        "untrusted_data": None,
        "errors": [error.model_dump(mode="json")],
        "truncated": False,
    }
    artifact = {
        "ok": False,
        "schema_fingerprint": schema_fingerprint,
        "query_fingerprint": None,
        "operation_name": None,
        "operation_type": None,
        "http_status": None,
        "latency_ms": None,
        "mutation_dispatched": False,
        "truncated": False,
        "canonical_error_codes": [error.code],
        "canonical_error_categories": [error.category],
        "has_graphql_errors": False,
        "schema_version": "1",
    }
    return (
        json.dumps(content_payload, separators=(",", ":"), ensure_ascii=False),
        artifact,
    )
