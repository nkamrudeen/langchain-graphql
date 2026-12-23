"""Data models, configuration schemas, protocols, and envelope types for gql_executor."""

from __future__ import annotations

import math
import ssl
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from langchain_graphql.schema_engine.errors import CanonicalError
from langchain_graphql.schema_engine.models import ValidatedDocument

PositiveStrictInt = Annotated[int, Field(strict=True, ge=1)]
NonNegativeStrictInt = Annotated[int, Field(strict=True, ge=0)]


def _validate_positive_finite_float(value: Any, field_name: str) -> float:
    """Validate that a timeout or delay value is a finite positive number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive finite number.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite number.")
    return numeric


class EndpointConfig(BaseModel):
    """Fail-closed pinned endpoint configuration for GraphQLExecutor."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    url: str
    allow_insecure_http: bool = False
    verify: bool | ssl.SSLContext = True
    proxy: str | None = None
    trust_env: bool = False
    extra_sensitive_header_names: frozenset[str] = frozenset()

    @field_validator("url")
    @classmethod
    def _validate_url_shape(cls, raw_url: str) -> str:
        """Validate URL syntax, reject userinfo and query secrets."""
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ValueError("Endpoint url must be a non-empty string.")
        stripped = raw_url.strip()
        parts = urlsplit(stripped)
        if parts.scheme not in {"https", "http"}:
            raise ValueError("Endpoint url must use 'https' or 'http' scheme.")
        if not parts.netloc or not parts.hostname:
            raise ValueError("Endpoint url must include a valid host.")
        if parts.username is not None or parts.password is not None:
            raise ValueError(
                "Endpoint url must not embed userinfo credentials; use headers or auth providers."
            )
        if parts.query:
            raise ValueError(
                "Endpoint url must not contain query parameters; supply auth via headers or auth providers."
            )
        if parts.fragment:
            raise ValueError("Endpoint url must not contain a URL fragment.")
        return stripped

    @field_validator("verify")
    @classmethod
    def _validate_verify(cls, value: Any) -> bool | ssl.SSLContext:
        """Accept only bool or ssl.SSLContext (matching httpx >= 0.28)."""
        if isinstance(value, (bool, ssl.SSLContext)):
            return value
        raise ValueError("verify must be a bool or ssl.SSLContext instance.")

    @field_validator("extra_sensitive_header_names", mode="before")
    @classmethod
    def _normalize_header_names(cls, value: Any) -> frozenset[str]:
        """Normalize custom sensitive header names to lowercase frozenset."""
        if value is None:
            return frozenset()
        if isinstance(value, str):
            raise ValueError(
                "extra_sensitive_header_names must be an iterable of strings."
            )
        normalized: set[str] = set()
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Sensitive header names must be non-empty strings.")
            normalized.add(item.strip().lower())
        return frozenset(normalized)

    @model_validator(mode="after")
    def _enforce_https_policy(self) -> EndpointConfig:
        """Require https:// unless allow_insecure_http=True is explicitly opted in."""
        parts = urlsplit(self.url)
        if parts.scheme == "http" and not self.allow_insecure_http:
            raise ValueError(
                "Plaintext 'http://' endpoints are disabled by default; "
                "use 'https://' or explicitly set allow_insecure_http=True."
            )
        return self


class TransportConfig(BaseModel):
    """Fail-closed phased timeout, pool, concurrency, and query retry settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    connect_timeout_s: float = 5.0
    read_timeout_s: float = 30.0
    write_timeout_s: float = 10.0
    pool_timeout_s: float = 5.0
    max_connections: PositiveStrictInt = 20
    max_keepalive_connections: PositiveStrictInt = 10
    max_concurrency: PositiveStrictInt = 10
    max_query_retries: NonNegativeStrictInt = 2
    retry_base_delay_s: float = 0.5
    retry_max_delay_s: float = 8.0
    accept_encoding: Literal["identity", "gzip, deflate"] = "identity"

    @field_validator(
        "connect_timeout_s",
        "read_timeout_s",
        "write_timeout_s",
        "pool_timeout_s",
        "retry_base_delay_s",
        "retry_max_delay_s",
        mode="before",
    )
    @classmethod
    def _validate_positive_floats(cls, value: Any, info: Any) -> float:
        """Ensure all timeout and backoff settings are positive finite floats."""
        return _validate_positive_finite_float(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_retry_bounds(self) -> TransportConfig:
        """Ensure retry_max_delay_s >= retry_base_delay_s."""
        if self.retry_max_delay_s < self.retry_base_delay_s:
            raise ValueError("retry_max_delay_s must be >= retry_base_delay_s.")
        return self


class ExecutorLimits(BaseModel):
    """Fail-closed wire streaming, JSON materialization, and output byte bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_wire_bytes: PositiveStrictInt = 5_242_880
    max_introspection_bytes: PositiveStrictInt = 10_485_760
    max_output_bytes: PositiveStrictInt = 8_192
    max_response_json_depth: PositiveStrictInt = 64
    max_response_json_elements: PositiveStrictInt = 250_000


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Framework-agnostic per-invocation context carrying strictly non-secret identifiers."""

    caller_id: str | None = None
    tenant_id: str | None = None
    correlation_id: str | None = None
    deadline_monotonic: float | None = None
    metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Freeze metadata copy and validate deadline_monotonic."""
        if self.deadline_monotonic is not None and (
            isinstance(self.deadline_monotonic, bool)
            or not isinstance(self.deadline_monotonic, (int, float))
            or not math.isfinite(float(self.deadline_monotonic))
        ):
            raise ValueError("deadline_monotonic must be a finite float or None.")
        if not isinstance(self.metadata, Mapping):
            raise ValueError(
                "metadata must be a mapping of string keys to string values."
            )
        copied: dict[str, str] = {}
        for key, value in self.metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError(
                    "ExecutionContext metadata keys and values must be strings."
                )
            copied[key] = value
        object.__setattr__(self, "metadata", MappingProxyType(copied))


@runtime_checkable
class AuthHeaderProvider(Protocol):
    """Protocol for caller-supplied sync or async per-invocation auth header providers."""

    def __call__(
        self,
        context: ExecutionContext,
    ) -> Mapping[str, str] | Awaitable[Mapping[str, str]]:
        """Resolve HTTP headers for a single GraphQL request."""
        ...


@runtime_checkable
class PreDispatchApprovalHook(Protocol):
    """Protocol for optional sync or async pre-dispatch approval gates."""

    def __call__(
        self,
        document: ValidatedDocument,
        context: ExecutionContext,
    ) -> bool | Awaitable[bool]:
        """Return True to permit dispatch or False to reject before sending HTTP."""
        ...


class GraphQLErrorItem(BaseModel):
    """Redacted, additive-only representation of an upstream GraphQL error entry."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    message: str
    locations: tuple[dict[str, int], ...] = ()
    path: tuple[str | int, ...] = ()
    extensions: dict[str, Any] = Field(default_factory=dict)


class ExecutionEnvelope(BaseModel):
    """Additive-only, size-bounded structured execution envelope returned by GraphQLExecutor."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    ok: bool
    data: Any = None
    graphql_errors: tuple[GraphQLErrorItem, ...] = ()
    canonical_errors: tuple[CanonicalError, ...] = ()
    truncated: bool = False
    http_status: int | None = None
    schema_fingerprint: str
    query_fingerprint: str | None = None
    operation_name: str | None = None
    operation_type: str | None = None
    mutation_dispatched: bool = False
    latency_ms: float | None = None
    schema_version: str = "1"
