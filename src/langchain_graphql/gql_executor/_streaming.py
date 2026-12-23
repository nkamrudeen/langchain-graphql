"""Dual raw/decompressed streaming wire reader and iterative JSON pruning."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from typing import Any

import httpx

from langchain_graphql.gql_executor.models import ExecutionEnvelope, GraphQLErrorItem
from langchain_graphql.schema_engine._json_guards import scan_json_text_limits
from langchain_graphql.schema_engine.errors import (
    CanonicalError,
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)

_TRUNCATED_SUFFIX = "...[truncated]"
_FLUSH_CHUNK_BYTES = 16_384
_SUPPORTED_ENCODINGS = frozenset({"", "identity", "gzip", "x-gzip", "deflate"})


@dataclass(frozen=True, slots=True)
class StreamReadResult:
    """Outcome of bounded raw/decompressed response streaming."""

    body_bytes: bytes
    raw_bytes_read: int
    decoded_bytes_read: int
    truncated: bool
    error: CanonicalError | None = None


def _check_content_length(
    response: httpx.Response, max_bytes: int
) -> StreamReadResult | None:
    """Reject responses whose declared Content-Length exceeds max_bytes before reading."""
    raw_header = response.headers.get("content-length")
    if not raw_header:
        return None
    try:
        declared_length = int(raw_header.strip())
    except ValueError:
        return None
    if declared_length > max_bytes:
        return StreamReadResult(
            body_bytes=b"",
            raw_bytes_read=0,
            decoded_bytes_read=0,
            truncated=True,
            error=make_canonical_error(
                ErrorCode.RESPONSE_TRUNCATED,
                ErrorCategory.TERMINAL,
                f"Response Content-Length ({declared_length} bytes) exceeded max wire cap ({max_bytes} bytes).",
                details={"declared_bytes": declared_length, "max_bytes": max_bytes},
            ),
        )
    return None


def _make_decompressor(
    content_encoding: str,
) -> tuple[Any | None, CanonicalError | None]:
    """Create a stdlib zlib incremental decompressor for supported encodings or fail closed."""
    normalized = content_encoding.strip().lower()
    if normalized in {"", "identity"}:
        return None, None
    if normalized not in _SUPPORTED_ENCODINGS:
        return None, make_canonical_error(
            ErrorCode.TRANSPORT_ERROR,
            ErrorCategory.TERMINAL,
            f"Unsupported Content-Encoding '{normalized}' rejected to prevent unbounded decompression.",
            details={"content_encoding": normalized},
        )
    wbits = 16 + zlib.MAX_WBITS if normalized in {"gzip", "x-gzip"} else zlib.MAX_WBITS
    return zlib.decompressobj(wbits), None


def _consume_chunk(
    chunk: bytes,
    *,
    decompressor: Any | None,
    output: bytearray,
    raw_bytes_read: int,
    max_bytes: int,
) -> tuple[int, CanonicalError | None, bool]:
    """Consume one raw wire chunk enforcing raw and decompressed byte caps."""
    raw_bytes_read += len(chunk)
    if raw_bytes_read > max_bytes:
        return (
            raw_bytes_read,
            make_canonical_error(
                ErrorCode.RESPONSE_TRUNCATED,
                ErrorCategory.TERMINAL,
                f"Response raw wire size exceeded max cap ({max_bytes} bytes).",
                details={"max_bytes": max_bytes},
            ),
            True,
        )

    if decompressor is None:
        if len(output) + len(chunk) > max_bytes:
            return (
                raw_bytes_read,
                make_canonical_error(
                    ErrorCode.RESPONSE_TRUNCATED,
                    ErrorCategory.TERMINAL,
                    f"Response body exceeded max cap ({max_bytes} bytes).",
                    details={"max_bytes": max_bytes},
                ),
                True,
            )
        output.extend(chunk)
        return raw_bytes_read, None, False

    remaining_budget = max_bytes - len(output)
    try:
        decoded = decompressor.decompress(chunk, remaining_budget + 1)
    except zlib.error:
        return (
            raw_bytes_read,
            make_canonical_error(
                ErrorCode.TRANSPORT_ERROR,
                ErrorCategory.TERMINAL,
                "Failed to decompress HTTP response stream.",
            ),
            False,
        )
    if len(output) + len(decoded) > max_bytes or decompressor.unconsumed_tail:
        return (
            raw_bytes_read,
            make_canonical_error(
                ErrorCode.RESPONSE_TRUNCATED,
                ErrorCategory.TERMINAL,
                f"Decompressed response body exceeded max cap ({max_bytes} bytes).",
                details={"max_bytes": max_bytes},
            ),
            True,
        )
    output.extend(decoded)
    return raw_bytes_read, None, False


def _flush_decompressor(
    decompressor: Any | None,
    *,
    output: bytearray,
    raw_bytes_read: int,
    max_bytes: int,
) -> StreamReadResult:
    """Flush remaining decompressed bytes while enforcing max_bytes."""
    if decompressor is not None:
        remaining_budget = max_bytes - len(output)
        try:
            tail = decompressor.flush(
                min(_FLUSH_CHUNK_BYTES, max(1, remaining_budget + 1))
            )
        except zlib.error:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=raw_bytes_read,
                decoded_bytes_read=len(output),
                truncated=False,
                error=make_canonical_error(
                    ErrorCode.TRANSPORT_ERROR,
                    ErrorCategory.TERMINAL,
                    "Failed to finalize HTTP response decompression.",
                ),
            )
        if len(output) + len(tail) > max_bytes:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=raw_bytes_read,
                decoded_bytes_read=len(output),
                truncated=True,
                error=make_canonical_error(
                    ErrorCode.RESPONSE_TRUNCATED,
                    ErrorCategory.TERMINAL,
                    f"Decompressed response body exceeded max cap ({max_bytes} bytes).",
                    details={"max_bytes": max_bytes},
                ),
            )
        output.extend(tail)

    return StreamReadResult(
        body_bytes=bytes(output),
        raw_bytes_read=raw_bytes_read,
        decoded_bytes_read=len(output),
        truncated=False,
        error=None,
    )


def read_response_bounded_sync(
    response: httpx.Response,
    *,
    max_bytes: int,
) -> StreamReadResult:
    """Stream response synchronously via iter_raw() enforcing raw and decoded byte caps."""
    early = _check_content_length(response, max_bytes)
    if early is not None:
        return early

    decompressor, encoding_error = _make_decompressor(
        response.headers.get("content-encoding", "")
    )
    if encoding_error is not None:
        return StreamReadResult(
            body_bytes=b"",
            raw_bytes_read=0,
            decoded_bytes_read=0,
            truncated=False,
            error=encoding_error,
        )

    if response.is_stream_consumed:
        buffered = response.content
        if len(buffered) > max_bytes:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=len(buffered),
                decoded_bytes_read=len(buffered),
                truncated=True,
                error=make_canonical_error(
                    ErrorCode.RESPONSE_TRUNCATED,
                    ErrorCategory.TERMINAL,
                    f"Response body exceeded max cap ({max_bytes} bytes).",
                    details={"max_bytes": max_bytes},
                ),
            )
        return StreamReadResult(
            body_bytes=buffered,
            raw_bytes_read=len(buffered),
            decoded_bytes_read=len(buffered),
            truncated=False,
            error=None,
        )

    output = bytearray()
    raw_bytes_read = 0
    for chunk in response.iter_raw():
        if not chunk:
            continue
        raw_bytes_read, error, truncated = _consume_chunk(
            chunk,
            decompressor=decompressor,
            output=output,
            raw_bytes_read=raw_bytes_read,
            max_bytes=max_bytes,
        )
        if error is not None:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=raw_bytes_read,
                decoded_bytes_read=len(output),
                truncated=truncated,
                error=error,
            )

    return _flush_decompressor(
        decompressor,
        output=output,
        raw_bytes_read=raw_bytes_read,
        max_bytes=max_bytes,
    )


async def read_response_bounded_async(
    response: httpx.Response,
    *,
    max_bytes: int,
) -> StreamReadResult:
    """Stream response asynchronously via aiter_raw() enforcing raw and decoded byte caps."""
    early = _check_content_length(response, max_bytes)
    if early is not None:
        return early

    decompressor, encoding_error = _make_decompressor(
        response.headers.get("content-encoding", "")
    )
    if encoding_error is not None:
        return StreamReadResult(
            body_bytes=b"",
            raw_bytes_read=0,
            decoded_bytes_read=0,
            truncated=False,
            error=encoding_error,
        )

    if response.is_stream_consumed:
        buffered = response.content
        if len(buffered) > max_bytes:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=len(buffered),
                decoded_bytes_read=len(buffered),
                truncated=True,
                error=make_canonical_error(
                    ErrorCode.RESPONSE_TRUNCATED,
                    ErrorCategory.TERMINAL,
                    f"Response body exceeded max cap ({max_bytes} bytes).",
                    details={"max_bytes": max_bytes},
                ),
            )
        return StreamReadResult(
            body_bytes=buffered,
            raw_bytes_read=len(buffered),
            decoded_bytes_read=len(buffered),
            truncated=False,
            error=None,
        )

    output = bytearray()
    raw_bytes_read = 0
    async for chunk in response.aiter_raw():
        if not chunk:
            continue
        raw_bytes_read, error, truncated = _consume_chunk(
            chunk,
            decompressor=decompressor,
            output=output,
            raw_bytes_read=raw_bytes_read,
            max_bytes=max_bytes,
        )
        if error is not None:
            return StreamReadResult(
                body_bytes=b"",
                raw_bytes_read=raw_bytes_read,
                decoded_bytes_read=len(output),
                truncated=truncated,
                error=error,
            )

    return _flush_decompressor(
        decompressor,
        output=output,
        raw_bytes_read=raw_bytes_read,
        max_bytes=max_bytes,
    )


def _reject_json_constant(token: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Invalid JSON constant: {token}")


def parse_bounded_json_bytes(
    raw_bytes: bytes,
    *,
    max_depth: int,
    max_elements: int,
) -> tuple[Any | None, CanonicalError | None]:
    """Decode UTF-8 bytes and iteratively validate JSON depth/elements before json.loads()."""
    try:
        decoded_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, make_canonical_error(
            ErrorCode.RESPONSE_INVALID_JSON,
            ErrorCategory.TERMINAL,
            "Response body is not valid UTF-8.",
        )

    try:
        scan_json_text_limits(
            decoded_text,
            max_depth=max_depth,
            max_elements=max_elements,
        )
    except SchemaEngineError as err:
        if err.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED:
            return None, make_canonical_error(
                ErrorCode.RESPONSE_TRUNCATED,
                ErrorCategory.TERMINAL,
                "Response JSON exceeded maximum nesting depth or element cap.",
            )
        return None, make_canonical_error(
            ErrorCode.RESPONSE_INVALID_JSON,
            ErrorCategory.TERMINAL,
            "Response body is not valid JSON.",
        )

    try:
        parsed = json.loads(decoded_text, parse_constant=_reject_json_constant)
    except (ValueError, TypeError):
        return None, make_canonical_error(
            ErrorCode.RESPONSE_INVALID_JSON,
            ErrorCategory.TERMINAL,
            "Response body could not be parsed as strict JSON.",
        )

    return parsed, None


def _envelope_json_size(envelope: ExecutionEnvelope) -> int:
    """Measure exact UTF-8 byte length of compact canonical ExecutionEnvelope JSON."""
    return len(
        json.dumps(
            envelope.model_dump(mode="json"),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )


def _iteratively_prune_value(
    value: Any,
    *,
    max_list_items: int,
    max_string_chars: int,
    max_depth: int,
) -> tuple[Any, bool]:
    """Iteratively prune a JSON-compatible tree without Python recursion."""
    if isinstance(value, str):
        if len(value) > max_string_chars:
            keep = max(0, max_string_chars - len(_TRUNCATED_SUFFIX))
            return value[:keep] + _TRUNCATED_SUFFIX, True
        return value, False
    if not isinstance(value, (dict, list, tuple)):
        return value, False

    was_pruned = False
    result_stack: list[Any] = []
    work_stack: list[tuple[Any, int, bool]] = [(value, 0, False)]

    while work_stack:
        current, depth, ready = work_stack.pop()
        if not ready:
            if isinstance(current, dict):
                if depth >= max_depth and current:
                    was_pruned = True
                    result_stack.append({"__truncated_keys__": len(current)})
                    continue
                keys = list(current.keys())
                work_stack.append((("dict", keys), depth, True))
                for key in reversed(keys):
                    work_stack.append((current[key], depth + 1, False))
            elif isinstance(current, (list, tuple)):
                if depth >= max_depth and current:
                    was_pruned = True
                    result_stack.append([{"__truncated_items__": len(current)}])
                    continue
                total = len(current)
                truncated_count = max(0, total - max_list_items)
                kept = list(current[:max_list_items])
                if truncated_count > 0:
                    was_pruned = True
                work_stack.append((("list", (len(kept), truncated_count)), depth, True))
                for item in reversed(kept):
                    work_stack.append((item, depth + 1, False))
            elif isinstance(current, str):
                if len(current) > max_string_chars:
                    was_pruned = True
                    keep = max(0, max_string_chars - len(_TRUNCATED_SUFFIX))
                    result_stack.append(current[:keep] + _TRUNCATED_SUFFIX)
                else:
                    result_stack.append(current)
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
                kept_count, truncated_count = meta
                items = result_stack[-kept_count:] if kept_count else []
                if kept_count:
                    del result_stack[-kept_count:]
                if truncated_count > 0:
                    items.append({"__truncated_items__": truncated_count})
                result_stack.append(items)

    return result_stack[0], was_pruned


def prune_execution_envelope(
    envelope: ExecutionEnvelope,
    *,
    max_output_bytes: int,
) -> ExecutionEnvelope:
    """Enforce <= max_output_bytes on ExecutionEnvelope prioritizing errors over data."""
    if _envelope_json_size(envelope) <= max_output_bytes:
        return envelope

    # Progressive iterative passes shrinking `data` first while keeping `graphql_errors` intact.
    prune_profiles: tuple[tuple[int, int, int], ...] = (
        (25, 512, 8),
        (10, 256, 6),
        (5, 128, 4),
        (2, 64, 3),
        (1, 32, 2),
        (0, 16, 1),
    )

    candidate = envelope
    if envelope.data is not None:
        for max_items, max_chars, max_depth in prune_profiles:
            pruned_data, _ = _iteratively_prune_value(
                envelope.data,
                max_list_items=max_items,
                max_string_chars=max_chars,
                max_depth=max_depth,
            )
            candidate = envelope.model_copy(
                update={"data": pruned_data, "truncated": True}
            )
            if _envelope_json_size(candidate) <= max_output_bytes:
                return candidate

        candidate = envelope.model_copy(
            update={"data": {"__truncated__": True}, "truncated": True}
        )
        if _envelope_json_size(candidate) <= max_output_bytes:
            return candidate

        candidate = envelope.model_copy(update={"data": None, "truncated": True})
        if _envelope_json_size(candidate) <= max_output_bytes:
            return candidate

    # If errors themselves still exceed max_output_bytes, progressively bound error messages/extensions.
    trimmed_graphql_errors: list[GraphQLErrorItem] = []
    for item in candidate.graphql_errors[:5]:
        short_msg = (
            item.message[:200] + _TRUNCATED_SUFFIX
            if len(item.message) > 200
            else item.message
        )
        trimmed_graphql_errors.append(
            GraphQLErrorItem(
                message=short_msg,
                locations=item.locations[:2],
                path=item.path[:8],
                extensions={},
            )
        )
    candidate = candidate.model_copy(
        update={
            "data": None,
            "graphql_errors": tuple(trimmed_graphql_errors),
            "truncated": True,
        }
    )
    if _envelope_json_size(candidate) <= max_output_bytes:
        return candidate

    # Last-resort compact error preservation.
    while (
        len(trimmed_graphql_errors) > 1
        and _envelope_json_size(candidate) > max_output_bytes
    ):
        trimmed_graphql_errors.pop()
        candidate = candidate.model_copy(
            update={"graphql_errors": tuple(trimmed_graphql_errors), "truncated": True}
        )

    if _envelope_json_size(candidate) > max_output_bytes and candidate.graphql_errors:
        candidate = candidate.model_copy(
            update={
                "graphql_errors": (
                    GraphQLErrorItem(message="GraphQL error output truncated."),
                ),
                "truncated": True,
            }
        )

    if _envelope_json_size(candidate) > max_output_bytes:
        compact_canonical = tuple(
            CanonicalError(
                code=err.code,
                category=err.category,
                message=err.message[:80],
                retryable=err.retryable,
                details={},
            )
            for err in candidate.canonical_errors[:2]
        )
        candidate = candidate.model_copy(
            update={
                "data": None,
                "graphql_errors": (),
                "canonical_errors": compact_canonical,
                "truncated": True,
            }
        )
    return candidate
