"""Credential redaction, Retry-After parsing, and URL sanitization helpers."""

from __future__ import annotations

import email.utils
import re
import time
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

DEFAULT_SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "x-access-token",
    }
)

_AUTH_SCHEME_PREFIX_RE = re.compile(
    r"^\s*(?:bearer|basic|token|apikey|digest)\s+(.+)$",
    re.IGNORECASE,
)
_URL_CREDENTIALS_RE = re.compile(r"(https?://)([^/@\s]+@)", re.IGNORECASE)
_BEARER_INLINE_RE = re.compile(
    r"(?i)\b(bearer|basic|token|apikey|digest)\s+[A-Za-z0-9._~+/=-]{6,}"
)
_REDACTED = "[REDACTED]"


def strip_url_credentials(url: str) -> str:
    """Return URL with any userinfo, query string, or fragment removed."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        numeric = float(stripped)
    except ValueError:
        numeric = None
    if numeric is not None:
        return max(0.0, numeric) if numeric == numeric else None

    try:
        parsed_dt = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    delta = parsed_dt.timestamp() - time.time()
    return max(0.0, delta)


class CredentialRedactor:
    """Iterative secret/token redactor scoped to a single request or executor."""

    def __init__(
        self,
        extra_sensitive_header_names: Iterable[str] = (),
    ) -> None:
        self._sensitive_headers: frozenset[str] = DEFAULT_SENSITIVE_HEADER_NAMES | {
            name.strip().lower()
            for name in extra_sensitive_header_names
            if isinstance(name, str) and name.strip()
        }
        self._secrets: list[str] = []
        self._secret_set: set[str] = set()

    def register_secret(self, raw_value: str) -> None:
        """Register a secret token (and stripped auth scheme payload) for redaction."""
        candidates = [raw_value]
        stripped = raw_value.strip()
        if stripped and stripped != raw_value:
            candidates.append(stripped)
        match = _AUTH_SCHEME_PREFIX_RE.match(stripped)
        if match:
            token_part = match.group(1).strip()
            if token_part:
                candidates.append(token_part)
        added = False
        for candidate in candidates:
            if len(candidate) >= 4 and candidate not in self._secret_set:
                self._secret_set.add(candidate)
                self._secrets.append(candidate)
                added = True
        if added:
            self._secrets.sort(key=len, reverse=True)

    def register_headers(
        self,
        headers: Mapping[str, str] | None,
        *,
        treat_all_values_as_sensitive: bool = False,
    ) -> None:
        """Register sensitive header values from static or dynamic header mappings."""
        if not headers:
            return
        for header_name, header_value in headers.items():
            normalized = header_name.strip().lower()
            if (
                treat_all_values_as_sensitive
                or normalized in self._sensitive_headers
                or (
                    "token" in normalized
                    or "secret" in normalized
                    or "key" in normalized
                    or "auth" in normalized
                    or "cookie" in normalized
                )
            ):
                self.register_secret(header_value)

    def redact_text(self, text: str) -> str:
        """Scrub registered secret values, inline bearer tokens, and URL credentials."""
        if not text:
            return text
        sanitized = text
        for secret in self._secrets:
            if secret in sanitized:
                sanitized = sanitized.replace(secret, _REDACTED)
        sanitized = _URL_CREDENTIALS_RE.sub(r"\1" + _REDACTED + "@", sanitized)
        sanitized = _BEARER_INLINE_RE.sub(
            lambda m: f"{m.group(1)} {_REDACTED}", sanitized
        )
        return sanitized

    def redact_json(self, value: Any) -> Any:
        """Iteratively redact all string values inside a JSON-compatible Python structure."""
        if isinstance(value, str):
            return self.redact_text(value)
        if not isinstance(value, (dict, list, tuple)):
            return value

        result_stack: list[Any] = []
        work_stack: list[tuple[Any, bool]] = [(value, False)]

        while work_stack:
            current, ready = work_stack.pop()
            if not ready:
                if isinstance(current, dict):
                    keys = list(current.keys())
                    work_stack.append((("dict", keys), True))
                    for key in reversed(keys):
                        work_stack.append((current[key], False))
                elif isinstance(current, (list, tuple)):
                    is_tuple = isinstance(current, tuple)
                    work_stack.append(
                        (("tuple" if is_tuple else "list", len(current)), True)
                    )
                    for item in reversed(current):
                        work_stack.append((item, False))
                elif isinstance(current, str):
                    result_stack.append(self.redact_text(current))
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
                    rebuilt: dict[Any, Any] = {}
                    for key, item_val in zip(keys, values, strict=True):
                        clean_key = (
                            self.redact_text(key) if isinstance(key, str) else key
                        )
                        rebuilt[clean_key] = item_val
                    result_stack.append(rebuilt)
                else:
                    count = meta
                    items = result_stack[-count:] if count else []
                    if count:
                        del result_stack[-count:]
                    result_stack.append(
                        tuple(items) if kind == "tuple" else list(items)
                    )

        return result_stack[0]
