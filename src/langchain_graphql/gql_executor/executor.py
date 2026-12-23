"""Pinned sync/async GraphQL-over-HTTP executor with atomic catalog snapshots."""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import threading
import time
import weakref
from collections.abc import Iterable, Mapping
from typing import Any

import httpx
from graphql import get_introspection_query

from langchain_graphql.gql_executor._redaction import (
    CredentialRedactor,
    parse_retry_after,
    strip_url_credentials,
)
from langchain_graphql.gql_executor._streaming import (
    parse_bounded_json_bytes,
    prune_execution_envelope,
    read_response_bounded_async,
    read_response_bounded_sync,
)
from langchain_graphql.gql_executor.models import (
    AuthHeaderProvider,
    EndpointConfig,
    ExecutionContext,
    ExecutionEnvelope,
    ExecutorLimits,
    GraphQLErrorItem,
    PreDispatchApprovalHook,
    TransportConfig,
)
from langchain_graphql.schema_engine._audit import dispatch_audit_event
from langchain_graphql.schema_engine.catalog import SchemaCatalog
from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import (
    AuditHook,
    CatalogViewLimits,
    CostEstimator,
    OperationType,
    SchemaIngestionLimits,
    SchemaPolicy,
    ValidatedDocument,
    ValidationLimits,
)
from langchain_graphql.schema_engine.validator import QueryValidator

_LOGGER = logging.getLogger(__name__)
_RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
_DISPATCH_SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {"content-type", "accept-encoding"}
)


def _normalize_endpoint(endpoint: EndpointConfig | str) -> EndpointConfig:
    """Coerce a raw URL string or EndpointConfig into a validated EndpointConfig."""
    if isinstance(endpoint, EndpointConfig):
        return endpoint
    return EndpointConfig(url=endpoint)


def _compute_remaining_deadline_s(context: ExecutionContext) -> float | None:
    """Return remaining seconds until deadline_monotonic, or None if unbounded."""
    if context.deadline_monotonic is None:
        return None
    return context.deadline_monotonic - time.monotonic()


def _build_attempt_timeout(
    config: TransportConfig,
    remaining_s: float | None,
) -> httpx.Timeout:
    """Build phased httpx.Timeout clamped to remaining caller deadline."""
    if remaining_s is None:
        return httpx.Timeout(
            connect=config.connect_timeout_s,
            read=config.read_timeout_s,
            write=config.write_timeout_s,
            pool=config.pool_timeout_s,
        )
    clamped = max(0.001, remaining_s)
    return httpx.Timeout(
        connect=min(config.connect_timeout_s, clamped),
        read=min(config.read_timeout_s, clamped),
        write=min(config.write_timeout_s, clamped),
        pool=min(config.pool_timeout_s, clamped),
    )


def _compute_backoff_delay_s(
    config: TransportConfig,
    *,
    attempt: int,
    retry_after_header: str | None,
    remaining_s: float | None,
) -> float | None:
    """Compute jittered backoff delay clamped to Retry-After and remaining deadline."""
    exponential = min(
        config.retry_max_delay_s,
        config.retry_base_delay_s * (2**attempt),
    )
    jittered = exponential * random.uniform(0.5, 1.0)
    parsed_retry_after = parse_retry_after(retry_after_header)
    if parsed_retry_after is not None:
        delay = min(config.retry_max_delay_s, max(jittered, parsed_retry_after))
    else:
        delay = jittered

    if remaining_s is not None:
        if remaining_s <= 0.0:
            return None
        delay = min(delay, remaining_s)
        if delay <= 0.0:
            return None
    return delay


def _build_request_headers(
    *,
    transport_config: TransportConfig,
    static_headers: Mapping[str, str],
    dynamic_headers: Mapping[str, str] | None,
    redactor: CredentialRedactor,
) -> dict[str, str]:
    """Merge pinned request headers with static and dynamic headers and register secrets."""
    merged: dict[str, str] = {}
    for key, value in static_headers.items():
        if key.lower() not in _DISPATCH_SENSITIVE_HEADERS:
            merged[key] = value
    if dynamic_headers:
        for key, value in dynamic_headers.items():
            if key.lower() not in _DISPATCH_SENSITIVE_HEADERS:
                merged[key] = value

    redactor.register_headers(static_headers, treat_all_values_as_sensitive=False)
    redactor.register_headers(dynamic_headers, treat_all_values_as_sensitive=True)

    merged["Content-Type"] = "application/json"
    merged["Accept-Encoding"] = transport_config.accept_encoding
    return merged


def _build_introspection_queries() -> tuple[str, str]:
    """Return (modern_introspection_query, fallback_2018_introspection_query)."""
    modern = get_introspection_query(
        descriptions=True,
        specified_by_url=True,
        directive_is_repeatable=True,
        schema_description=True,
        input_value_deprecation=True,
    )
    fallback_2018 = get_introspection_query()
    return modern, fallback_2018


def _parse_graphql_error_items(
    raw_errors: Any,
    redactor: CredentialRedactor,
) -> tuple[GraphQLErrorItem, ...]:
    """Normalize and redact upstream GraphQL errors[] entries."""
    if not isinstance(raw_errors, list):
        return ()
    items: list[GraphQLErrorItem] = []
    for entry in raw_errors:
        if not isinstance(entry, Mapping):
            continue
        raw_message = entry.get("message")
        message = (
            redactor.redact_text(raw_message)
            if isinstance(raw_message, str)
            else "Upstream GraphQL error."
        )
        locations: list[dict[str, int]] = []
        raw_locations = entry.get("locations")
        if isinstance(raw_locations, list):
            for loc in raw_locations:
                if isinstance(loc, Mapping):
                    clean_loc: dict[str, int] = {}
                    for loc_key in ("line", "column"):
                        loc_val = loc.get(loc_key)
                        if isinstance(loc_val, int) and not isinstance(loc_val, bool):
                            clean_loc[loc_key] = loc_val
                    if clean_loc:
                        locations.append(clean_loc)
        path_items: list[str | int] = []
        raw_path = entry.get("path")
        if isinstance(raw_path, list):
            for segment in raw_path:
                if isinstance(segment, str):
                    path_items.append(redactor.redact_text(segment))
                elif isinstance(segment, int) and not isinstance(segment, bool):
                    path_items.append(segment)
        raw_extensions = entry.get("extensions")
        extensions: dict[str, Any] = {}
        if isinstance(raw_extensions, Mapping):
            redacted_ext = redactor.redact_json(dict(raw_extensions))
            if isinstance(redacted_ext, dict):
                extensions = redacted_ext
        items.append(
            GraphQLErrorItem(
                message=message,
                locations=tuple(locations),
                path=tuple(path_items),
                extensions=extensions,
            )
        )
    return tuple(items)


def _classify_http_error(
    *,
    status_code: int,
    operation_type: OperationType,
) -> tuple[CanonicalError, bool]:
    """Map non-200 HTTP status to (CanonicalError, should_retry_query)."""
    if status_code in {401, 403}:
        return (
            make_canonical_error(
                ErrorCode.AUTH_PROVIDER_ERROR,
                ErrorCategory.TERMINAL,
                f"GraphQL endpoint rejected authentication/authorization (HTTP {status_code}).",
                details={"http_status": status_code},
            ),
            False,
        )

    if operation_type == OperationType.MUTATION:
        if status_code >= 500 or status_code == 429:
            return (
                make_canonical_error(
                    ErrorCode.MUTATION_OUTCOME_AMBIGUOUS,
                    ErrorCategory.TERMINAL,
                    f"Dispatched mutation received HTTP {status_code}; outcome is ambiguous and will not be auto-retried.",
                    details={"http_status": status_code},
                ),
                False,
            )
        return (
            make_canonical_error(
                ErrorCode.TRANSPORT_ERROR,
                ErrorCategory.TERMINAL,
                f"GraphQL endpoint returned HTTP {status_code}.",
                details={"http_status": status_code},
            ),
            False,
        )

    # Query operation
    if status_code == 429:
        return (
            make_canonical_error(
                ErrorCode.TRANSPORT_RATE_LIMITED,
                ErrorCategory.TRANSPORT_RETRYABLE,
                "GraphQL endpoint rate-limited the request (HTTP 429).",
                details={"http_status": status_code},
            ),
            True,
        )
    if status_code in _RETRYABLE_HTTP_STATUSES:
        return (
            make_canonical_error(
                ErrorCode.TRANSPORT_ERROR,
                ErrorCategory.TRANSPORT_RETRYABLE,
                f"GraphQL endpoint returned transient HTTP {status_code}.",
                details={"http_status": status_code},
            ),
            True,
        )
    if status_code >= 500:
        return (
            make_canonical_error(
                ErrorCode.TRANSPORT_ERROR,
                ErrorCategory.TRANSPORT_RETRYABLE,
                f"GraphQL endpoint returned server error HTTP {status_code}.",
                details={"http_status": status_code},
            ),
            False,
        )
    return (
        make_canonical_error(
            ErrorCode.TRANSPORT_ERROR,
            ErrorCategory.TERMINAL,
            f"GraphQL endpoint returned HTTP {status_code}.",
            details={"http_status": status_code},
        ),
        False,
    )


def _classify_transport_exception(
    exc: Exception,
    *,
    operation_type: OperationType,
) -> tuple[CanonicalError, bool]:
    """Map httpx exception to redacted (CanonicalError, should_retry_query)."""
    if operation_type == OperationType.MUTATION:
        return (
            make_canonical_error(
                ErrorCode.MUTATION_OUTCOME_AMBIGUOUS,
                ErrorCategory.TERMINAL,
                "Dispatched mutation failed with a transport error or timeout; outcome is ambiguous and will not be auto-retried.",
                details={"exception_type": type(exc).__name__},
            ),
            False,
        )

    if isinstance(exc, httpx.TimeoutException):
        return (
            make_canonical_error(
                ErrorCode.TRANSPORT_TIMEOUT,
                ErrorCategory.TRANSPORT_RETRYABLE,
                "GraphQL request timed out.",
                details={"exception_type": type(exc).__name__},
            ),
            True,
        )

    return (
        make_canonical_error(
            ErrorCode.TRANSPORT_ERROR,
            ErrorCategory.TRANSPORT_RETRYABLE,
            "GraphQL transport request failed.",
            details={"exception_type": type(exc).__name__},
        ),
        True,
    )


def _create_sync_client(
    endpoint: EndpointConfig,
    transport_config: TransportConfig,
    httpx_auth: httpx.Auth | None,
) -> httpx.Client:
    """Create a hardened internal synchronous httpx.Client."""
    limits = httpx.Limits(
        max_connections=transport_config.max_connections,
        max_keepalive_connections=transport_config.max_keepalive_connections,
    )
    return httpx.Client(
        verify=endpoint.verify,
        proxy=endpoint.proxy,
        trust_env=endpoint.trust_env,
        follow_redirects=False,
        limits=limits,
        auth=httpx_auth,
    )


def _create_async_client(
    endpoint: EndpointConfig,
    transport_config: TransportConfig,
    httpx_auth: httpx.Auth | None,
) -> httpx.AsyncClient:
    """Create a hardened internal asynchronous httpx.AsyncClient."""
    limits = httpx.Limits(
        max_connections=transport_config.max_connections,
        max_keepalive_connections=transport_config.max_keepalive_connections,
    )
    return httpx.AsyncClient(
        verify=endpoint.verify,
        proxy=endpoint.proxy,
        trust_env=endpoint.trust_env,
        follow_redirects=False,
        limits=limits,
        auth=httpx_auth,
    )


def _emit_audit_sync(
    audit_hook: AuditHook | None,
    *,
    fail_closed_audit: bool,
    event_type: str,
    context: ExecutionContext,
    schema_fingerprint: str | None,
    operation_name: str | None = None,
    operation_type: str | None = None,
    query_fingerprint: str | None = None,
    error_codes: tuple[str, ...] = (),
    details: dict[str, Any] | None = None,
) -> CanonicalError | None:
    """Dispatch a credential-free AuditEvent synchronously."""
    return dispatch_audit_event(
        audit_hook,
        fail_closed_audit=fail_closed_audit,
        event_type=event_type,
        correlation_id=context.correlation_id,
        schema_fingerprint=schema_fingerprint,
        operation_name=operation_name,
        operation_type=operation_type,
        query_fingerprint=query_fingerprint,
        error_codes=error_codes,
        details=details,
    )


async def _emit_audit_async(
    audit_hook: AuditHook | None,
    *,
    fail_closed_audit: bool,
    event_type: str,
    context: ExecutionContext,
    schema_fingerprint: str | None,
    operation_name: str | None = None,
    operation_type: str | None = None,
    query_fingerprint: str | None = None,
    error_codes: tuple[str, ...] = (),
    details: dict[str, Any] | None = None,
) -> CanonicalError | None:
    """Dispatch a credential-free AuditEvent off the event loop via asyncio.to_thread."""
    if audit_hook is None:
        return None
    return await asyncio.to_thread(
        dispatch_audit_event,
        audit_hook,
        fail_closed_audit=fail_closed_audit,
        event_type=event_type,
        correlation_id=context.correlation_id,
        schema_fingerprint=schema_fingerprint,
        operation_name=operation_name,
        operation_type=operation_type,
        query_fingerprint=query_fingerprint,
        error_codes=error_codes,
        details=details,
    )


class GraphQLExecutor:
    """Pinned sync/async GraphQL executor with single-pass validation and atomic snapshots."""

    def __init__(
        self,
        endpoint: EndpointConfig | str,
        *,
        catalog: SchemaCatalog,
        validation_limits: ValidationLimits | None = None,
        cost_estimator: CostEstimator | None = None,
        transport_config: TransportConfig | None = None,
        executor_limits: ExecutorLimits | None = None,
        static_headers: Mapping[str, str] | None = None,
        auth_header_provider: AuthHeaderProvider | None = None,
        httpx_auth: httpx.Auth | None = None,
        pre_dispatch_approval: PreDispatchApprovalHook | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        sync_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._endpoint: EndpointConfig = _normalize_endpoint(endpoint)
        self._endpoint_url: str = strip_url_credentials(self._endpoint.url)
        self._validation_limits: ValidationLimits | None = validation_limits
        self._cost_estimator: CostEstimator | None = cost_estimator
        self._transport_config: TransportConfig = (
            TransportConfig() if transport_config is None else transport_config
        )
        self._executor_limits: ExecutorLimits = (
            ExecutorLimits() if executor_limits is None else executor_limits
        )
        self._static_headers: dict[str, str] = (
            dict(static_headers) if static_headers is not None else {}
        )
        self._auth_header_provider: AuthHeaderProvider | None = auth_header_provider
        self._httpx_auth: httpx.Auth | None = httpx_auth
        self._pre_dispatch_approval: PreDispatchApprovalHook | None = (
            pre_dispatch_approval
        )
        self._audit_hook: AuditHook | None = audit_hook
        self._fail_closed_audit: bool = fail_closed_audit

        initial_validator = QueryValidator(
            catalog,
            limits=validation_limits,
            cost_estimator=cost_estimator,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
        )
        self._snapshot_lock = threading.Lock()
        self._snapshot: tuple[SchemaCatalog, QueryValidator] = (
            catalog,
            initial_validator,
        )

        self._injected_sync_client: httpx.Client | None = sync_client
        self._owned_sync_client: httpx.Client | None = None
        self._sync_client_lock = threading.Lock()

        self._injected_async_client: httpx.AsyncClient | None = async_client
        self._owned_async_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, httpx.AsyncClient
        ] = weakref.WeakKeyDictionary()

        self._sync_semaphore = threading.Semaphore(
            self._transport_config.max_concurrency
        )
        self._async_semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    @property
    def catalog(self) -> SchemaCatalog:
        """Return the current atomic immutable SchemaCatalog snapshot."""
        return self._snapshot[0]

    @property
    def validator(self) -> QueryValidator:
        """Return the QueryValidator bound to the current atomic catalog snapshot."""
        return self._snapshot[1]

    @property
    def endpoint_url(self) -> str:
        """Return the credential-stripped pinned GraphQL endpoint URL."""
        return self._endpoint_url

    @property
    def executor_limits(self) -> ExecutorLimits:
        """Return the active ExecutorLimits configuration."""
        return self._executor_limits

    @property
    def transport_config(self) -> TransportConfig:
        """Return the active TransportConfig configuration."""
        return self._transport_config

    def _get_sync_client(self) -> httpx.Client:
        """Return caller-injected or lazily created owned synchronous httpx.Client."""
        if self._injected_sync_client is not None:
            return self._injected_sync_client
        with self._sync_client_lock:
            if self._owned_sync_client is None or self._owned_sync_client.is_closed:
                self._owned_sync_client = _create_sync_client(
                    self._endpoint,
                    self._transport_config,
                    self._httpx_auth,
                )
            return self._owned_sync_client

    def _get_async_client(self) -> httpx.AsyncClient:
        """Return caller-injected or event-loop-scoped owned httpx.AsyncClient."""
        if self._injected_async_client is not None:
            return self._injected_async_client
        loop = asyncio.get_running_loop()
        client = self._owned_async_clients.get(loop)
        if client is None or client.is_closed:
            client = _create_async_client(
                self._endpoint,
                self._transport_config,
                self._httpx_auth,
            )
            self._owned_async_clients[loop] = client
        return client

    def _get_async_semaphore(self) -> asyncio.Semaphore:
        """Return event-loop-local asyncio.Semaphore for max_concurrency."""
        loop = asyncio.get_running_loop()
        semaphore = self._async_semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._transport_config.max_concurrency)
            self._async_semaphores[loop] = semaphore
        return semaphore

    def close(self) -> None:
        """Close internally owned synchronous httpx.Client (never closes injected clients)."""
        with self._sync_client_lock:
            if (
                self._owned_sync_client is not None
                and not self._owned_sync_client.is_closed
            ):
                self._owned_sync_client.close()
                self._owned_sync_client = None

    async def aclose(self) -> None:
        """Close internally owned async client for the current loop and sync client."""
        loop = asyncio.get_running_loop()
        client = self._owned_async_clients.pop(loop, None)
        if client is not None and not client.is_closed:
            await client.aclose()
        self.close()

    def __enter__(self) -> GraphQLExecutor:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> GraphQLExecutor:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    @classmethod
    def _resolve_dynamic_headers_sync(
        cls,
        provider: AuthHeaderProvider | None,
        context: ExecutionContext,
    ) -> tuple[Mapping[str, str] | None, CanonicalError | None]:
        """Invoke sync auth_header_provider with redacted error containment."""
        if provider is None:
            return None, None
        try:
            headers: Any = provider(context)
            if inspect.isawaitable(headers):
                return None, make_canonical_error(
                    ErrorCode.AUTH_PROVIDER_ERROR,
                    ErrorCategory.TERMINAL,
                    "Async auth_header_provider cannot be invoked on synchronous execute() path.",
                )
            if not isinstance(headers, Mapping):
                return None, make_canonical_error(
                    ErrorCode.AUTH_PROVIDER_ERROR,
                    ErrorCategory.TERMINAL,
                    "Auth header provider returned a non-mapping value.",
                )
            return headers, None
        except Exception:
            return None, make_canonical_error(
                ErrorCode.AUTH_PROVIDER_ERROR,
                ErrorCategory.TERMINAL,
                "Authentication header provider failed.",
            )

    @classmethod
    async def _resolve_dynamic_headers_async(
        cls,
        provider: AuthHeaderProvider | None,
        context: ExecutionContext,
    ) -> tuple[Mapping[str, str] | None, CanonicalError | None]:
        """Invoke sync (offloaded via to_thread) or async auth_header_provider safely."""
        if provider is None:
            return None, None
        try:
            headers: Any
            if inspect.iscoroutinefunction(provider):
                headers = await provider(context)
            else:
                result: Any = await asyncio.to_thread(provider, context)
                headers = await result if inspect.isawaitable(result) else result
            if not isinstance(headers, Mapping):
                return None, make_canonical_error(
                    ErrorCode.AUTH_PROVIDER_ERROR,
                    ErrorCategory.TERMINAL,
                    "Auth header provider returned a non-mapping value.",
                )
            return headers, None
        except Exception:
            return None, make_canonical_error(
                ErrorCode.AUTH_PROVIDER_ERROR,
                ErrorCategory.TERMINAL,
                "Authentication header provider failed.",
            )

    @classmethod
    def introspect(
        cls,
        endpoint: EndpointConfig | str,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        transport_config: TransportConfig | None = None,
        executor_limits: ExecutorLimits | None = None,
        static_headers: Mapping[str, str] | None = None,
        auth_header_provider: AuthHeaderProvider | None = None,
        httpx_auth: httpx.Auth | None = None,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        sync_client: httpx.Client | None = None,
    ) -> SchemaCatalog:
        """Caller-only isolated synchronous bootstrap introspection with 2018-spec fallback."""
        ep_config = _normalize_endpoint(endpoint)
        t_config = TransportConfig() if transport_config is None else transport_config
        e_limits = ExecutorLimits() if executor_limits is None else executor_limits
        ctx = ExecutionContext() if execution_context is None else execution_context
        s_headers = dict(static_headers) if static_headers is not None else {}

        redactor = CredentialRedactor(ep_config.extra_sensitive_header_names)
        dynamic_headers, auth_err = cls._resolve_dynamic_headers_sync(
            auth_header_provider, ctx
        )
        if auth_err is not None:
            _emit_audit_sync(
                audit_hook,
                fail_closed_audit=fail_closed_audit,
                event_type="introspection_failed",
                context=ctx,
                schema_fingerprint=None,
                error_codes=(auth_err.code,),
            )
            raise SchemaEngineError(auth_err)

        headers = _build_request_headers(
            transport_config=t_config,
            static_headers=s_headers,
            dynamic_headers=dynamic_headers,
            redactor=redactor,
        )

        owns_client = sync_client is None
        client = (
            _create_sync_client(ep_config, t_config, httpx_auth)
            if sync_client is None
            else sync_client
        )
        queries = _build_introspection_queries()
        last_error: CanonicalError | None = None

        try:
            for idx, introspection_query in enumerate(queries):
                remaining_s = _compute_remaining_deadline_s(ctx)
                if remaining_s is not None and remaining_s <= 0.0:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_TIMEOUT,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection deadline exceeded before dispatch.",
                    )
                    break
                timeout = _build_attempt_timeout(t_config, remaining_s)
                try:
                    with client.stream(
                        "POST",
                        ep_config.url,
                        json={"query": introspection_query},
                        headers=headers,
                        timeout=timeout,
                    ) as response:
                        status_code = response.status_code
                        stream_result = read_response_bounded_sync(
                            response,
                            max_bytes=e_limits.max_introspection_bytes,
                        )
                except httpx.TimeoutException:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_TIMEOUT,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection request timed out.",
                    )
                    break
                except httpx.HTTPError:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_ERROR,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection HTTP request failed.",
                    )
                    break

                if stream_result.error is not None:
                    last_error = stream_result.error
                    break

                if status_code == 400 and idx == 0:
                    # Fallback to minimal 2018-spec introspection query.
                    continue
                if status_code != 200:
                    err, _ = _classify_http_error(
                        status_code=status_code,
                        operation_type=OperationType.QUERY,
                    )
                    last_error = err
                    break

                parsed, json_err = parse_bounded_json_bytes(
                    stream_result.body_bytes,
                    max_depth=e_limits.max_response_json_depth,
                    max_elements=e_limits.max_response_json_elements,
                )
                if json_err is not None or not isinstance(parsed, Mapping):
                    last_error = (
                        json_err
                        if json_err is not None
                        else make_canonical_error(
                            ErrorCode.RESPONSE_INVALID_JSON,
                            ErrorCategory.TERMINAL,
                            "Introspection response must be a JSON object.",
                        )
                    )
                    break

                data_payload = parsed.get("data")
                errors_payload = parsed.get("errors")
                if (
                    idx == 0
                    and errors_payload
                    and (
                        not isinstance(data_payload, Mapping)
                        or "__schema" not in data_payload
                    )
                ):
                    # Modern introspection fields rejected by older GraphQL server; fallback once.
                    continue

                if (
                    not isinstance(data_payload, Mapping)
                    or "__schema" not in data_payload
                ):
                    last_error = make_canonical_error(
                        ErrorCode.SCHEMA_INGESTION_ERROR,
                        ErrorCategory.TERMINAL,
                        "Introspection response did not contain data.__schema.",
                    )
                    break

                catalog = SchemaCatalog.from_introspection(
                    parsed,
                    policy=policy,
                    ingestion_limits=ingestion_limits,
                    view_limits=view_limits,
                    schema_version=schema_version,
                    audit_hook=audit_hook,
                    fail_closed_audit=fail_closed_audit,
                    correlation_id=ctx.correlation_id,
                )
                audit_err = _emit_audit_sync(
                    audit_hook,
                    fail_closed_audit=fail_closed_audit,
                    event_type="introspection_loaded",
                    context=ctx,
                    schema_fingerprint=catalog.schema_fingerprint,
                    details={"used_2018_fallback": idx == 1},
                )
                if audit_err is not None:
                    raise SchemaEngineError(audit_err)
                return catalog
        finally:
            if owns_client:
                client.close()

        final_error = (
            last_error
            if last_error is not None
            else make_canonical_error(
                ErrorCode.SCHEMA_INGESTION_ERROR,
                ErrorCategory.TERMINAL,
                "Failed to load GraphQL schema via introspection.",
            )
        )
        audit_err = _emit_audit_sync(
            audit_hook,
            fail_closed_audit=fail_closed_audit,
            event_type="introspection_failed",
            context=ctx,
            schema_fingerprint=None,
            error_codes=(final_error.code,),
        )
        if audit_err is not None:
            raise SchemaEngineError(audit_err)
        raise SchemaEngineError(final_error)

    @classmethod
    async def aintrospect(
        cls,
        endpoint: EndpointConfig | str,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        transport_config: TransportConfig | None = None,
        executor_limits: ExecutorLimits | None = None,
        static_headers: Mapping[str, str] | None = None,
        auth_header_provider: AuthHeaderProvider | None = None,
        httpx_auth: httpx.Auth | None = None,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        async_client: httpx.AsyncClient | None = None,
    ) -> SchemaCatalog:
        """Caller-only isolated asynchronous bootstrap introspection with off-loop parsing."""
        ep_config = _normalize_endpoint(endpoint)
        t_config = TransportConfig() if transport_config is None else transport_config
        e_limits = ExecutorLimits() if executor_limits is None else executor_limits
        ctx = ExecutionContext() if execution_context is None else execution_context
        s_headers = dict(static_headers) if static_headers is not None else {}

        redactor = CredentialRedactor(ep_config.extra_sensitive_header_names)
        dynamic_headers, auth_err = await cls._resolve_dynamic_headers_async(
            auth_header_provider, ctx
        )
        if auth_err is not None:
            await _emit_audit_async(
                audit_hook,
                fail_closed_audit=fail_closed_audit,
                event_type="introspection_failed",
                context=ctx,
                schema_fingerprint=None,
                error_codes=(auth_err.code,),
            )
            raise SchemaEngineError(auth_err)

        headers = _build_request_headers(
            transport_config=t_config,
            static_headers=s_headers,
            dynamic_headers=dynamic_headers,
            redactor=redactor,
        )

        owns_client = async_client is None
        client = (
            _create_async_client(ep_config, t_config, httpx_auth)
            if async_client is None
            else async_client
        )
        queries = _build_introspection_queries()
        last_error: CanonicalError | None = None

        try:
            for idx, introspection_query in enumerate(queries):
                remaining_s = _compute_remaining_deadline_s(ctx)
                if remaining_s is not None and remaining_s <= 0.0:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_TIMEOUT,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection deadline exceeded before dispatch.",
                    )
                    break
                timeout = _build_attempt_timeout(t_config, remaining_s)
                try:
                    async with client.stream(
                        "POST",
                        ep_config.url,
                        json={"query": introspection_query},
                        headers=headers,
                        timeout=timeout,
                    ) as response:
                        status_code = response.status_code
                        stream_result = await read_response_bounded_async(
                            response,
                            max_bytes=e_limits.max_introspection_bytes,
                        )
                except httpx.TimeoutException:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_TIMEOUT,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection request timed out.",
                    )
                    break
                except httpx.HTTPError:
                    last_error = make_canonical_error(
                        ErrorCode.TRANSPORT_ERROR,
                        ErrorCategory.TRANSPORT_RETRYABLE,
                        "Introspection HTTP request failed.",
                    )
                    break

                if stream_result.error is not None:
                    last_error = stream_result.error
                    break

                if status_code == 400 and idx == 0:
                    continue
                if status_code != 200:
                    err, _ = _classify_http_error(
                        status_code=status_code,
                        operation_type=OperationType.QUERY,
                    )
                    last_error = err
                    break

                parsed, json_err = await asyncio.to_thread(
                    parse_bounded_json_bytes,
                    stream_result.body_bytes,
                    max_depth=e_limits.max_response_json_depth,
                    max_elements=e_limits.max_response_json_elements,
                )
                if json_err is not None or not isinstance(parsed, Mapping):
                    last_error = (
                        json_err
                        if json_err is not None
                        else make_canonical_error(
                            ErrorCode.RESPONSE_INVALID_JSON,
                            ErrorCategory.TERMINAL,
                            "Introspection response must be a JSON object.",
                        )
                    )
                    break

                data_payload = parsed.get("data")
                errors_payload = parsed.get("errors")
                if (
                    idx == 0
                    and errors_payload
                    and (
                        not isinstance(data_payload, Mapping)
                        or "__schema" not in data_payload
                    )
                ):
                    continue

                if (
                    not isinstance(data_payload, Mapping)
                    or "__schema" not in data_payload
                ):
                    last_error = make_canonical_error(
                        ErrorCode.SCHEMA_INGESTION_ERROR,
                        ErrorCategory.TERMINAL,
                        "Introspection response did not contain data.__schema.",
                    )
                    break

                catalog = await asyncio.to_thread(
                    SchemaCatalog.from_introspection,
                    parsed,
                    policy=policy,
                    ingestion_limits=ingestion_limits,
                    view_limits=view_limits,
                    schema_version=schema_version,
                    audit_hook=audit_hook,
                    fail_closed_audit=fail_closed_audit,
                    correlation_id=ctx.correlation_id,
                )
                audit_err = await _emit_audit_async(
                    audit_hook,
                    fail_closed_audit=fail_closed_audit,
                    event_type="introspection_loaded",
                    context=ctx,
                    schema_fingerprint=catalog.schema_fingerprint,
                    details={"used_2018_fallback": idx == 1},
                )
                if audit_err is not None:
                    raise SchemaEngineError(audit_err)
                return catalog
        finally:
            if owns_client:
                await client.aclose()

        final_error = (
            last_error
            if last_error is not None
            else make_canonical_error(
                ErrorCode.SCHEMA_INGESTION_ERROR,
                ErrorCategory.TERMINAL,
                "Failed to load GraphQL schema via introspection.",
            )
        )
        audit_err = await _emit_audit_async(
            audit_hook,
            fail_closed_audit=fail_closed_audit,
            event_type="introspection_failed",
            context=ctx,
            schema_fingerprint=None,
            error_codes=(final_error.code,),
        )
        if audit_err is not None:
            raise SchemaEngineError(audit_err)
        raise SchemaEngineError(final_error)

    @classmethod
    def from_introspection(
        cls,
        endpoint: EndpointConfig | str,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        validation_limits: ValidationLimits | None = None,
        cost_estimator: CostEstimator | None = None,
        transport_config: TransportConfig | None = None,
        executor_limits: ExecutorLimits | None = None,
        static_headers: Mapping[str, str] | None = None,
        auth_header_provider: AuthHeaderProvider | None = None,
        httpx_auth: httpx.Auth | None = None,
        pre_dispatch_approval: PreDispatchApprovalHook | None = None,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        sync_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> GraphQLExecutor:
        """Bootstrap a SchemaCatalog via live introspection and return a bound GraphQLExecutor."""
        catalog = cls.introspect(
            endpoint,
            policy=policy,
            ingestion_limits=ingestion_limits,
            view_limits=view_limits,
            transport_config=transport_config,
            executor_limits=executor_limits,
            static_headers=static_headers,
            auth_header_provider=auth_header_provider,
            httpx_auth=httpx_auth,
            execution_context=execution_context,
            schema_version=schema_version,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            sync_client=sync_client,
        )
        return cls(
            endpoint,
            catalog=catalog,
            validation_limits=validation_limits,
            cost_estimator=cost_estimator,
            transport_config=transport_config,
            executor_limits=executor_limits,
            static_headers=static_headers,
            auth_header_provider=auth_header_provider,
            httpx_auth=httpx_auth,
            pre_dispatch_approval=pre_dispatch_approval,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            sync_client=sync_client,
            async_client=async_client,
        )

    @classmethod
    async def afrom_introspection(
        cls,
        endpoint: EndpointConfig | str,
        *,
        policy: SchemaPolicy | None = None,
        ingestion_limits: SchemaIngestionLimits | None = None,
        view_limits: CatalogViewLimits | None = None,
        validation_limits: ValidationLimits | None = None,
        cost_estimator: CostEstimator | None = None,
        transport_config: TransportConfig | None = None,
        executor_limits: ExecutorLimits | None = None,
        static_headers: Mapping[str, str] | None = None,
        auth_header_provider: AuthHeaderProvider | None = None,
        httpx_auth: httpx.Auth | None = None,
        pre_dispatch_approval: PreDispatchApprovalHook | None = None,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
        audit_hook: AuditHook | None = None,
        fail_closed_audit: bool = False,
        sync_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> GraphQLExecutor:
        """Async bootstrap via live introspection returning a bound GraphQLExecutor."""
        catalog = await cls.aintrospect(
            endpoint,
            policy=policy,
            ingestion_limits=ingestion_limits,
            view_limits=view_limits,
            transport_config=transport_config,
            executor_limits=executor_limits,
            static_headers=static_headers,
            auth_header_provider=auth_header_provider,
            httpx_auth=httpx_auth,
            execution_context=execution_context,
            schema_version=schema_version,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            async_client=async_client,
        )
        return cls(
            endpoint,
            catalog=catalog,
            validation_limits=validation_limits,
            cost_estimator=cost_estimator,
            transport_config=transport_config,
            executor_limits=executor_limits,
            static_headers=static_headers,
            auth_header_provider=auth_header_provider,
            httpx_auth=httpx_auth,
            pre_dispatch_approval=pre_dispatch_approval,
            audit_hook=audit_hook,
            fail_closed_audit=fail_closed_audit,
            sync_client=sync_client,
            async_client=async_client,
        )

    def refresh_catalog(
        self,
        *,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
    ) -> SchemaCatalog:
        """Atomically refresh the catalog snapshot reusing the existing sync httpx pool."""
        current_catalog, _ = self._snapshot
        new_catalog = self.introspect(
            self._endpoint,
            policy=current_catalog.policy,
            transport_config=self._transport_config,
            executor_limits=self._executor_limits,
            static_headers=self._static_headers,
            auth_header_provider=self._auth_header_provider,
            httpx_auth=self._httpx_auth,
            execution_context=execution_context,
            schema_version=schema_version,
            audit_hook=self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            sync_client=self._get_sync_client(),
        )
        new_validator = QueryValidator(
            new_catalog,
            limits=self._validation_limits,
            cost_estimator=self._cost_estimator,
            audit_hook=self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
        )
        with self._snapshot_lock:
            self._snapshot = (new_catalog, new_validator)
        return new_catalog

    async def arefresh_catalog(
        self,
        *,
        execution_context: ExecutionContext | None = None,
        schema_version: str | None = None,
    ) -> SchemaCatalog:
        """Atomically refresh the catalog snapshot reusing the existing async httpx pool."""
        current_catalog, _ = self._snapshot
        new_catalog = await self.aintrospect(
            self._endpoint,
            policy=current_catalog.policy,
            transport_config=self._transport_config,
            executor_limits=self._executor_limits,
            static_headers=self._static_headers,
            auth_header_provider=self._auth_header_provider,
            httpx_auth=self._httpx_auth,
            execution_context=execution_context,
            schema_version=schema_version,
            audit_hook=self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            async_client=self._get_async_client(),
        )
        new_validator = QueryValidator(
            new_catalog,
            limits=self._validation_limits,
            cost_estimator=self._cost_estimator,
            audit_hook=self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
        )
        with self._snapshot_lock:
            self._snapshot = (new_catalog, new_validator)
        return new_catalog

    def _validate_single_pass(
        self,
        operation: str | ValidatedDocument,
        *,
        validator: QueryValidator,
        variables: Mapping[str, Any] | None,
        operation_name: str | None,
        allowed_operation_types: Iterable[OperationType | str] | None,
        context: ExecutionContext,
    ) -> tuple[ValidatedDocument | None, tuple[CanonicalError, ...]]:
        """Execute Stage 1 single-pass validation or O(1) ValidatedDocument verification."""
        if isinstance(operation, ValidatedDocument):
            if variables is not None or operation_name is not None:
                return None, (
                    make_canonical_error(
                        ErrorCode.VALIDATED_DOCUMENT_MISMATCH,
                        ErrorCategory.TERMINAL,
                        "Cannot override variables or operation_name when passing a ValidatedDocument.",
                    ),
                )
            verify_error = validator.verify_document(
                operation,
                allowed_operation_types=allowed_operation_types,
            )
            if verify_error is not None:
                return None, (verify_error,)
            if operation.operation_type == OperationType.MUTATION:
                return None, (
                    make_canonical_error(
                        ErrorCode.MUTATION_DISABLED,
                        ErrorCategory.TERMINAL,
                        "GraphQL mutations are disabled in langchain-graphql v1.0 (read-only search/query release).",
                    ),
                )
            return operation, ()

        raw_operation: Any = operation
        if not isinstance(raw_operation, str):
            return None, (
                make_canonical_error(
                    ErrorCode.QUERY_SYNTAX_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    "Operation must be a GraphQL query string or ValidatedDocument.",
                ),
            )

        verdict = validator.validate(
            raw_operation,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=allowed_operation_types,
            correlation_id=context.correlation_id,
        )
        if not verdict.valid or verdict.document is None:
            return None, verdict.errors
        if verdict.document.operation_type == OperationType.MUTATION:
            return None, (
                make_canonical_error(
                    ErrorCode.MUTATION_DISABLED,
                    ErrorCategory.TERMINAL,
                    "GraphQL mutations are disabled in langchain-graphql v1.0 (read-only search/query release).",
                ),
            )
        return verdict.document, ()

    def _run_approval_sync(
        self,
        hook: PreDispatchApprovalHook | None,
        document: ValidatedDocument,
        context: ExecutionContext,
    ) -> CanonicalError | None:
        """Run optional synchronous pre-dispatch approval hook with fail-closed containment."""
        if hook is None:
            return None
        try:
            approved = hook(document, context)
            if inspect.isawaitable(approved):
                return make_canonical_error(
                    ErrorCode.MUTATION_APPROVAL_ERROR,
                    ErrorCategory.TERMINAL,
                    "Async pre_dispatch_approval hook cannot be invoked on synchronous execute() path.",
                )
        except Exception:
            return make_canonical_error(
                ErrorCode.MUTATION_APPROVAL_ERROR,
                ErrorCategory.TERMINAL,
                "Pre-dispatch approval hook failed.",
            )
        if approved is not True:
            return make_canonical_error(
                ErrorCode.MUTATION_APPROVAL_REJECTED,
                ErrorCategory.TERMINAL,
                "Operation was rejected by the pre-dispatch approval hook.",
            )
        return None

    async def _run_approval_async(
        self,
        hook: PreDispatchApprovalHook | None,
        document: ValidatedDocument,
        context: ExecutionContext,
    ) -> CanonicalError | None:
        """Run optional sync (via to_thread) or async pre-dispatch approval hook safely."""
        if hook is None:
            return None
        try:
            if inspect.iscoroutinefunction(hook):
                approved = await hook(document, context)
            else:
                result = await asyncio.to_thread(hook, document, context)
                approved = await result if inspect.isawaitable(result) else result
        except Exception:
            return make_canonical_error(
                ErrorCode.MUTATION_APPROVAL_ERROR,
                ErrorCategory.TERMINAL,
                "Pre-dispatch approval hook failed.",
            )
        if approved is not True:
            return make_canonical_error(
                ErrorCode.MUTATION_APPROVAL_REJECTED,
                ErrorCategory.TERMINAL,
                "Operation was rejected by the pre-dispatch approval hook.",
            )
        return None

    def _build_json_payload(self, document: ValidatedDocument) -> dict[str, Any]:
        """Build the GraphQL-over-HTTP JSON request body from a ValidatedDocument."""
        body: dict[str, Any] = {"query": document.normalized_ast}
        if document.coerced_variables:
            body["variables"] = _thaw_json_value(document.coerced_variables)
        if document.operation_name is not None:
            body["operationName"] = document.operation_name
        return body

    def _finalize_envelope(
        self,
        envelope: ExecutionEnvelope,
        *,
        audit_error: CanonicalError | None,
    ) -> ExecutionEnvelope:
        """Attach fail-closed audit errors and enforce <= max_output_bytes pruning."""
        final = envelope
        if audit_error is not None:
            final = final.model_copy(
                update={
                    "ok": False,
                    "canonical_errors": (*final.canonical_errors, audit_error),
                }
            )
        return prune_execution_envelope(
            final,
            max_output_bytes=self._executor_limits.max_output_bytes,
        )

    def _parse_response_into_envelope(
        self,
        *,
        body_bytes: bytes,
        http_status: int,
        document: ValidatedDocument,
        redactor: CredentialRedactor,
        mutation_dispatched: bool,
        latency_ms: float,
    ) -> ExecutionEnvelope:
        """Parse bounded JSON bytes into a redacted ExecutionEnvelope."""
        parsed, json_err = parse_bounded_json_bytes(
            body_bytes,
            max_depth=self._executor_limits.max_response_json_depth,
            max_elements=self._executor_limits.max_response_json_elements,
        )
        if json_err is not None or not isinstance(parsed, Mapping):
            err = (
                json_err
                if json_err is not None
                else make_canonical_error(
                    ErrorCode.RESPONSE_INVALID_JSON,
                    ErrorCategory.TERMINAL,
                    "GraphQL response body must be a JSON object.",
                )
            )
            return ExecutionEnvelope(
                ok=False,
                canonical_errors=(err,),
                truncated=(err.code == ErrorCode.RESPONSE_TRUNCATED),
                http_status=http_status,
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                mutation_dispatched=mutation_dispatched,
                latency_ms=latency_ms,
            )

        if "data" not in parsed and "errors" not in parsed:
            err = make_canonical_error(
                ErrorCode.RESPONSE_INVALID_JSON,
                ErrorCategory.TERMINAL,
                "GraphQL response JSON object must contain 'data' or 'errors'.",
            )
            return ExecutionEnvelope(
                ok=False,
                canonical_errors=(err,),
                http_status=http_status,
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                mutation_dispatched=mutation_dispatched,
                latency_ms=latency_ms,
            )

        raw_data = parsed.get("data")
        redacted_data = redactor.redact_json(raw_data) if raw_data is not None else None
        graphql_errors = _parse_graphql_error_items(parsed.get("errors"), redactor)

        return ExecutionEnvelope(
            ok=len(graphql_errors) == 0,
            data=redacted_data,
            graphql_errors=graphql_errors,
            canonical_errors=(),
            truncated=False,
            http_status=http_status,
            schema_fingerprint=document.schema_fingerprint,
            query_fingerprint=document.query_fingerprint,
            operation_name=document.operation_name,
            operation_type=document.operation_type.value,
            mutation_dispatched=mutation_dispatched,
            latency_ms=latency_ms,
        )

    def execute(
        self,
        operation: str | ValidatedDocument,
        *,
        variables: Mapping[str, Any] | None = None,
        operation_name: str | None = None,
        allowed_operation_types: Iterable[OperationType | str] | None = None,
        execution_context: ExecutionContext | None = None,
        pre_dispatch_approval: PreDispatchApprovalHook | None = None,
    ) -> ExecutionEnvelope:
        """Validate and execute a GraphQL operation synchronously (non-throwing)."""
        started_monotonic = time.monotonic()
        ctx = ExecutionContext() if execution_context is None else execution_context
        catalog, validator = self._snapshot

        # 1. Single-pass validation gate
        document, validation_errors = self._validate_single_pass(
            operation,
            validator=validator,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=allowed_operation_types,
            context=ctx,
        )
        if document is None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=validation_errors,
                schema_fingerprint=catalog.schema_fingerprint,
                operation_name=operation_name
                if isinstance(operation_name, str)
                else None,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = _emit_audit_sync(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_denied",
                context=ctx,
                schema_fingerprint=catalog.schema_fingerprint,
                operation_name=envelope.operation_name,
                error_codes=tuple(e.code for e in validation_errors),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        # 2. Pre-dispatch approval gate
        effective_approval = (
            pre_dispatch_approval
            if pre_dispatch_approval is not None
            else self._pre_dispatch_approval
        )
        approval_err = self._run_approval_sync(effective_approval, document, ctx)
        if approval_err is not None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(approval_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = _emit_audit_sync(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_denied",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(approval_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        # 3. Deadline & auth header resolution
        remaining_s = _compute_remaining_deadline_s(ctx)
        if remaining_s is not None and remaining_s <= 0.0:
            timeout_err = make_canonical_error(
                ErrorCode.TRANSPORT_TIMEOUT,
                ErrorCategory.TRANSPORT_RETRYABLE,
                "Execution deadline exceeded before request dispatch.",
            )
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(timeout_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = _emit_audit_sync(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_failed",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(timeout_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        redactor = CredentialRedactor(self._endpoint.extra_sensitive_header_names)
        dynamic_headers, auth_err = self._resolve_dynamic_headers_sync(
            self._auth_header_provider, ctx
        )
        if auth_err is not None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(auth_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = _emit_audit_sync(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_failed",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(auth_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        headers = _build_request_headers(
            transport_config=self._transport_config,
            static_headers=self._static_headers,
            dynamic_headers=dynamic_headers,
            redactor=redactor,
        )
        request_body = self._build_json_payload(document)
        client = self._get_sync_client()
        max_attempts = (
            1
            if document.operation_type == OperationType.MUTATION
            else 1 + self._transport_config.max_query_retries
        )

        # 4. Bounded concurrency + streaming dispatch + query-only backoff loop
        mutation_dispatched = False
        retry_attempts = 0
        final_envelope: ExecutionEnvelope | None = None

        for attempt in range(max_attempts):
            remaining_s = _compute_remaining_deadline_s(ctx)
            if remaining_s is not None and remaining_s <= 0.0:
                err = make_canonical_error(
                    ErrorCode.TRANSPORT_TIMEOUT,
                    ErrorCategory.TRANSPORT_RETRYABLE,
                    "Execution deadline exceeded during retry loop.",
                )
                final_envelope = ExecutionEnvelope(
                    ok=False,
                    canonical_errors=(err,),
                    schema_fingerprint=document.schema_fingerprint,
                    query_fingerprint=document.query_fingerprint,
                    operation_name=document.operation_name,
                    operation_type=document.operation_type.value,
                    mutation_dispatched=mutation_dispatched,
                    latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
                )
                break

            attempt_timeout = _build_attempt_timeout(
                self._transport_config, remaining_s
            )
            should_retry = False
            retry_after_header: str | None = None

            self._sync_semaphore.acquire()
            try:
                if document.operation_type == OperationType.MUTATION:
                    mutation_dispatched = True
                try:
                    with client.stream(
                        "POST",
                        self._endpoint.url,
                        json=request_body,
                        headers=headers,
                        timeout=attempt_timeout,
                    ) as response:
                        status_code = response.status_code
                        retry_after_header = response.headers.get("retry-after")
                        if status_code != 200:
                            http_err, should_retry = _classify_http_error(
                                status_code=status_code,
                                operation_type=document.operation_type,
                            )
                            final_envelope = ExecutionEnvelope(
                                ok=False,
                                canonical_errors=(http_err,),
                                http_status=status_code,
                                schema_fingerprint=document.schema_fingerprint,
                                query_fingerprint=document.query_fingerprint,
                                operation_name=document.operation_name,
                                operation_type=document.operation_type.value,
                                mutation_dispatched=mutation_dispatched,
                                latency_ms=(time.monotonic() - started_monotonic)
                                * 1000.0,
                            )
                        else:
                            stream_result = read_response_bounded_sync(
                                response,
                                max_bytes=self._executor_limits.max_wire_bytes,
                            )
                            if stream_result.error is not None:
                                final_envelope = ExecutionEnvelope(
                                    ok=False,
                                    canonical_errors=(stream_result.error,),
                                    truncated=stream_result.truncated,
                                    http_status=status_code,
                                    schema_fingerprint=document.schema_fingerprint,
                                    query_fingerprint=document.query_fingerprint,
                                    operation_name=document.operation_name,
                                    operation_type=document.operation_type.value,
                                    mutation_dispatched=mutation_dispatched,
                                    latency_ms=(time.monotonic() - started_monotonic)
                                    * 1000.0,
                                )
                            else:
                                final_envelope = self._parse_response_into_envelope(
                                    body_bytes=stream_result.body_bytes,
                                    http_status=status_code,
                                    document=document,
                                    redactor=redactor,
                                    mutation_dispatched=mutation_dispatched,
                                    latency_ms=(time.monotonic() - started_monotonic)
                                    * 1000.0,
                                )
                except Exception as exc:
                    trans_err, should_retry = _classify_transport_exception(
                        exc,
                        operation_type=document.operation_type,
                    )
                    final_envelope = ExecutionEnvelope(
                        ok=False,
                        canonical_errors=(trans_err,),
                        schema_fingerprint=document.schema_fingerprint,
                        query_fingerprint=document.query_fingerprint,
                        operation_name=document.operation_name,
                        operation_type=document.operation_type.value,
                        mutation_dispatched=mutation_dispatched,
                        latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
                    )
            finally:
                # Release concurrency slot BEFORE sleeping for backoff!
                self._sync_semaphore.release()

            if not should_retry or attempt + 1 >= max_attempts:
                break

            remaining_after = _compute_remaining_deadline_s(ctx)
            sleep_s = _compute_backoff_delay_s(
                self._transport_config,
                attempt=attempt,
                retry_after_header=retry_after_header,
                remaining_s=remaining_after,
            )
            if sleep_s is None:
                break
            retry_attempts += 1
            time.sleep(sleep_s)

        if final_envelope is None:
            final_envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(
                    make_canonical_error(
                        ErrorCode.TRANSPORT_ERROR,
                        ErrorCategory.TERMINAL,
                        "Execution finished without a response envelope.",
                    ),
                ),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                mutation_dispatched=mutation_dispatched,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
        final_envelope = prune_execution_envelope(
            final_envelope,
            max_output_bytes=self._executor_limits.max_output_bytes,
        )
        audit_err = _emit_audit_sync(
            self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            event_type="execution_succeeded"
            if final_envelope.ok
            else "execution_failed",
            context=ctx,
            schema_fingerprint=document.schema_fingerprint,
            operation_name=document.operation_name,
            operation_type=document.operation_type.value,
            query_fingerprint=document.query_fingerprint,
            error_codes=tuple(e.code for e in final_envelope.canonical_errors),
            details={
                "http_status": final_envelope.http_status,
                "truncated": final_envelope.truncated,
                "mutation_dispatched": final_envelope.mutation_dispatched,
                "retry_attempts": retry_attempts,
                "latency_ms": final_envelope.latency_ms,
            },
        )
        return self._finalize_envelope(final_envelope, audit_error=audit_err)

    async def aexecute(
        self,
        operation: str | ValidatedDocument,
        *,
        variables: Mapping[str, Any] | None = None,
        operation_name: str | None = None,
        allowed_operation_types: Iterable[OperationType | str] | None = None,
        execution_context: ExecutionContext | None = None,
        pre_dispatch_approval: PreDispatchApprovalHook | None = None,
    ) -> ExecutionEnvelope:
        """Validate and execute a GraphQL operation asynchronously (non-throwing)."""
        started_monotonic = time.monotonic()
        ctx = ExecutionContext() if execution_context is None else execution_context
        catalog, validator = self._snapshot

        # 1. Single-pass validation gate
        document, validation_errors = self._validate_single_pass(
            operation,
            validator=validator,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=allowed_operation_types,
            context=ctx,
        )
        if document is None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=validation_errors,
                schema_fingerprint=catalog.schema_fingerprint,
                operation_name=operation_name
                if isinstance(operation_name, str)
                else None,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = await _emit_audit_async(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_denied",
                context=ctx,
                schema_fingerprint=catalog.schema_fingerprint,
                operation_name=envelope.operation_name,
                error_codes=tuple(e.code for e in validation_errors),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        # 2. Pre-dispatch approval gate
        effective_approval = (
            pre_dispatch_approval
            if pre_dispatch_approval is not None
            else self._pre_dispatch_approval
        )
        approval_err = await self._run_approval_async(effective_approval, document, ctx)
        if approval_err is not None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(approval_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = await _emit_audit_async(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_denied",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(approval_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        # 3. Deadline & auth header resolution
        remaining_s = _compute_remaining_deadline_s(ctx)
        if remaining_s is not None and remaining_s <= 0.0:
            timeout_err = make_canonical_error(
                ErrorCode.TRANSPORT_TIMEOUT,
                ErrorCategory.TRANSPORT_RETRYABLE,
                "Execution deadline exceeded before request dispatch.",
            )
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(timeout_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = await _emit_audit_async(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_failed",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(timeout_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        redactor = CredentialRedactor(self._endpoint.extra_sensitive_header_names)
        dynamic_headers, auth_err = await self._resolve_dynamic_headers_async(
            self._auth_header_provider, ctx
        )
        if auth_err is not None:
            envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(auth_err,),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
            audit_err = await _emit_audit_async(
                self._audit_hook,
                fail_closed_audit=self._fail_closed_audit,
                event_type="execution_failed",
                context=ctx,
                schema_fingerprint=document.schema_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                query_fingerprint=document.query_fingerprint,
                error_codes=(auth_err.code,),
            )
            return self._finalize_envelope(envelope, audit_error=audit_err)

        headers = _build_request_headers(
            transport_config=self._transport_config,
            static_headers=self._static_headers,
            dynamic_headers=dynamic_headers,
            redactor=redactor,
        )
        request_body = self._build_json_payload(document)
        client = self._get_async_client()
        semaphore = self._get_async_semaphore()
        max_attempts = (
            1
            if document.operation_type == OperationType.MUTATION
            else 1 + self._transport_config.max_query_retries
        )

        # 4. Bounded concurrency + streaming dispatch + query-only backoff loop
        mutation_dispatched = False
        retry_attempts = 0
        final_envelope: ExecutionEnvelope | None = None

        for attempt in range(max_attempts):
            remaining_s = _compute_remaining_deadline_s(ctx)
            if remaining_s is not None and remaining_s <= 0.0:
                err = make_canonical_error(
                    ErrorCode.TRANSPORT_TIMEOUT,
                    ErrorCategory.TRANSPORT_RETRYABLE,
                    "Execution deadline exceeded during retry loop.",
                )
                final_envelope = ExecutionEnvelope(
                    ok=False,
                    canonical_errors=(err,),
                    schema_fingerprint=document.schema_fingerprint,
                    query_fingerprint=document.query_fingerprint,
                    operation_name=document.operation_name,
                    operation_type=document.operation_type.value,
                    mutation_dispatched=mutation_dispatched,
                    latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
                )
                break

            attempt_timeout = _build_attempt_timeout(
                self._transport_config, remaining_s
            )
            should_retry = False
            retry_after_header: str | None = None

            await semaphore.acquire()
            try:
                if document.operation_type == OperationType.MUTATION:
                    mutation_dispatched = True
                try:
                    async with client.stream(
                        "POST",
                        self._endpoint.url,
                        json=request_body,
                        headers=headers,
                        timeout=attempt_timeout,
                    ) as response:
                        status_code = response.status_code
                        retry_after_header = response.headers.get("retry-after")
                        if status_code != 200:
                            http_err, should_retry = _classify_http_error(
                                status_code=status_code,
                                operation_type=document.operation_type,
                            )
                            final_envelope = ExecutionEnvelope(
                                ok=False,
                                canonical_errors=(http_err,),
                                http_status=status_code,
                                schema_fingerprint=document.schema_fingerprint,
                                query_fingerprint=document.query_fingerprint,
                                operation_name=document.operation_name,
                                operation_type=document.operation_type.value,
                                mutation_dispatched=mutation_dispatched,
                                latency_ms=(time.monotonic() - started_monotonic)
                                * 1000.0,
                            )
                        else:
                            stream_result = await read_response_bounded_async(
                                response,
                                max_bytes=self._executor_limits.max_wire_bytes,
                            )
                            if stream_result.error is not None:
                                final_envelope = ExecutionEnvelope(
                                    ok=False,
                                    canonical_errors=(stream_result.error,),
                                    truncated=stream_result.truncated,
                                    http_status=status_code,
                                    schema_fingerprint=document.schema_fingerprint,
                                    query_fingerprint=document.query_fingerprint,
                                    operation_name=document.operation_name,
                                    operation_type=document.operation_type.value,
                                    mutation_dispatched=mutation_dispatched,
                                    latency_ms=(time.monotonic() - started_monotonic)
                                    * 1000.0,
                                )
                            else:
                                final_envelope = self._parse_response_into_envelope(
                                    body_bytes=stream_result.body_bytes,
                                    http_status=status_code,
                                    document=document,
                                    redactor=redactor,
                                    mutation_dispatched=mutation_dispatched,
                                    latency_ms=(time.monotonic() - started_monotonic)
                                    * 1000.0,
                                )
                except Exception as exc:
                    trans_err, should_retry = _classify_transport_exception(
                        exc,
                        operation_type=document.operation_type,
                    )
                    final_envelope = ExecutionEnvelope(
                        ok=False,
                        canonical_errors=(trans_err,),
                        schema_fingerprint=document.schema_fingerprint,
                        query_fingerprint=document.query_fingerprint,
                        operation_name=document.operation_name,
                        operation_type=document.operation_type.value,
                        mutation_dispatched=mutation_dispatched,
                        latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
                    )
            finally:
                # Release concurrency slot BEFORE sleeping for backoff!
                semaphore.release()

            if not should_retry or attempt + 1 >= max_attempts:
                break

            remaining_after = _compute_remaining_deadline_s(ctx)
            sleep_s = _compute_backoff_delay_s(
                self._transport_config,
                attempt=attempt,
                retry_after_header=retry_after_header,
                remaining_s=remaining_after,
            )
            if sleep_s is None:
                break
            retry_attempts += 1
            await asyncio.sleep(sleep_s)

        if final_envelope is None:
            final_envelope = ExecutionEnvelope(
                ok=False,
                canonical_errors=(
                    make_canonical_error(
                        ErrorCode.TRANSPORT_ERROR,
                        ErrorCategory.TERMINAL,
                        "Execution finished without a response envelope.",
                    ),
                ),
                schema_fingerprint=document.schema_fingerprint,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type.value,
                mutation_dispatched=mutation_dispatched,
                latency_ms=(time.monotonic() - started_monotonic) * 1000.0,
            )
        final_envelope = prune_execution_envelope(
            final_envelope,
            max_output_bytes=self._executor_limits.max_output_bytes,
        )
        audit_err = await _emit_audit_async(
            self._audit_hook,
            fail_closed_audit=self._fail_closed_audit,
            event_type="execution_succeeded"
            if final_envelope.ok
            else "execution_failed",
            context=ctx,
            schema_fingerprint=document.schema_fingerprint,
            operation_name=document.operation_name,
            operation_type=document.operation_type.value,
            query_fingerprint=document.query_fingerprint,
            error_codes=tuple(e.code for e in final_envelope.canonical_errors),
            details={
                "http_status": final_envelope.http_status,
                "truncated": final_envelope.truncated,
                "mutation_dispatched": final_envelope.mutation_dispatched,
                "retry_attempts": retry_attempts,
                "latency_ms": final_envelope.latency_ms,
            },
        )
        return self._finalize_envelope(final_envelope, audit_error=audit_err)


def _thaw_json_value(value: Any) -> Any:
    """Iteratively convert frozen MappingProxyType/tuple trees to JSON-serializable dict/list."""
    if not isinstance(value, (Mapping, tuple, list)):
        return value

    result_stack: list[Any] = []
    work_stack: list[tuple[Any, bool]] = [(value, False)]

    while work_stack:
        current, ready = work_stack.pop()
        if not ready:
            if isinstance(current, Mapping):
                keys = list(current.keys())
                work_stack.append((("dict", keys), True))
                for key in reversed(keys):
                    work_stack.append((current[key], False))
            elif isinstance(current, (tuple, list)):
                work_stack.append((("list", len(current)), True))
                for item in reversed(current):
                    work_stack.append((item, False))
            else:
                result_stack.append(current)
        else:
            kind, meta = current
            if kind == "dict":
                keys = meta
                count = len(keys)
                values = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(dict(zip(keys, values, strict=True)))
            else:
                count = meta
                items = result_stack[-count:] if count else []
                if count:
                    del result_stack[-count:]
                result_stack.append(items)

    return result_stack[0]
