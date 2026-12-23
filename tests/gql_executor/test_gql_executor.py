"""Comprehensive offline unit tests for langchain_graphql.gql_executor."""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
import time
from typing import Any

import httpx
import pytest
from graphql import build_schema, get_introspection_query, graphql_sync
from pydantic import ValidationError

from langchain_graphql.gql_executor import (
    EndpointConfig,
    ExecutionContext,
    ExecutionEnvelope,
    ExecutorLimits,
    GraphQLExecutor,
    TransportConfig,
)
from langchain_graphql.schema_engine import (
    AuditEvent,
    ErrorCategory,
    ErrorCode,
    OperationType,
    SchemaCatalog,
    SchemaEngineError,
    SchemaPolicy,
)

PETSTORE_SDL = """
type Pet {
  id: ID!
  name: String!
  status: String!
}

type Query {
  pet(petId: ID!): Pet
  pets: [Pet!]!
  secretAdmin: String!
}

type Mutation {
  renamePet(petId: ID!, name: String!): Pet
}
"""

PETSTORE_SDL_V2 = """
type Pet {
  id: ID!
  name: String!
  status: String!
  nickname: String
}

type Query {
  pet(petId: ID!): Pet
  pets: [Pet!]!
}
"""


def _make_catalog() -> SchemaCatalog:
    return SchemaCatalog.from_sdl(
        PETSTORE_SDL,
        policy=SchemaPolicy(
            allow_mutations=False,
            query_denylist=frozenset({"secretAdmin"}),
        ),
    )


def _introspection_payload(sdl: str = PETSTORE_SDL) -> dict[str, Any]:
    schema = build_schema(sdl)
    res = graphql_sync(schema, get_introspection_query())
    assert res.errors is None
    return {"data": res.data}


def _make_mock_clients(
    handler: Any,
) -> tuple[httpx.Client, httpx.AsyncClient]:
    transport = httpx.MockTransport(handler)
    return (
        httpx.Client(transport=transport),
        httpx.AsyncClient(transport=transport),
    )


def test_gql_executor_has_zero_langchain_imports() -> None:
    """Verify gql_executor stays strictly framework-agnostic."""
    import langchain_graphql.gql_executor as mod

    assert mod is not None
    # Check module source imports do not reference langchain_core or langgraph
    for name in (
        "langchain_graphql.gql_executor.models",
        "langchain_graphql.gql_executor._redaction",
        "langchain_graphql.gql_executor._streaming",
        "langchain_graphql.gql_executor.executor",
    ):
        loaded = sys.modules[name]
        assert loaded.__file__ is not None
        with open(loaded.__file__, encoding="utf-8") as fh:
            text = fh.read()
        assert "langchain_core" not in text
        assert "langgraph" not in text


def test_endpoint_config_hardening() -> None:
    """EndpointConfig rejects plaintext http by default, embedded creds, query params, and unknown kwargs."""
    with pytest.raises(ValidationError):
        EndpointConfig(url="http://api.example.com/graphql")

    allowed = EndpointConfig(
        url="http://localhost:8000/graphql",
        allow_insecure_http=True,
    )
    assert allowed.trust_env is False

    with pytest.raises(ValidationError):
        EndpointConfig(url="https://user:pass@api.example.com/graphql")

    with pytest.raises(ValidationError):
        EndpointConfig(url="https://api.example.com/graphql?token=abc")

    with pytest.raises(ValidationError):
        EndpointConfig(url="https://api.example.com/graphql", unknown_field=True)  # type: ignore[call-arg]


def test_single_pass_gate_blocks_invalid_and_policy_queries_with_zero_http() -> None:
    """Invalid, denied, introspection, and mismatched ValidatedDocument trigger zero HTTP requests."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": {"pet": {"id": "1"}}})

    sync_client, async_client = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        sync_client=sync_client,
        async_client=async_client,
    )

    # Denied root query
    env1 = executor.execute("query { secretAdmin }")
    assert not env1.ok
    assert env1.canonical_errors[0].code == ErrorCode.OPERATION_POLICY_DENIED

    # Blocked introspection on execute()
    env2 = executor.execute("query { __schema { queryType { name } } }")
    assert not env2.ok
    assert env2.canonical_errors[0].code == ErrorCode.INTROSPECTION_FORBIDDEN

    # Blocked mutation
    env3 = executor.execute('mutation { renamePet(petId: "1", name: "X") { id } }')
    assert not env3.ok
    assert env3.canonical_errors[0].code == ErrorCode.MUTATION_DISABLED

    # Tampered ValidatedDocument override
    valid = executor.validator.validate('query { pet(petId: "1") { id } }')
    assert valid.document is not None
    env4 = executor.execute(valid.document, variables={"petId": "2"})
    assert not env4.ok
    assert env4.canonical_errors[0].code == ErrorCode.VALIDATED_DOCUMENT_MISMATCH

    # ValidatedDocument from different catalog
    other_catalog = SchemaCatalog.from_sdl(PETSTORE_SDL_V2)
    other_validator = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=other_catalog,
        sync_client=sync_client,
    ).validator
    other_doc = other_validator.validate('query { pet(petId: "1") { id } }').document
    assert other_doc is not None
    env5 = executor.execute(other_doc)
    assert not env5.ok
    assert env5.canonical_errors[0].code == ErrorCode.VALIDATED_DOCUMENT_MISMATCH

    assert calls == 0
    # Caller-injected clients are not closed by executor.close()
    executor.close()
    assert not sync_client.is_closed
    sync_client.close()


def test_sync_and_async_execution_parity_with_partial_errors() -> None:
    """Sync and async execution preserve HTTP 200 partial data + errors identically."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "identity"
        body = json.loads(request.content.decode("utf-8"))
        assert "pet" in body["query"]
        return httpx.Response(
            200,
            json={
                "data": {"pet": {"id": "10", "name": "Milo"}},
                "errors": [
                    {
                        "message": "Partial field warning",
                        "path": ["pet", "status"],
                        "locations": [{"line": 1, "column": 5}],
                    }
                ],
            },
        )

    sync_client, async_client = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        sync_client=sync_client,
        async_client=async_client,
    )

    query = "query GetPet($id: ID!) { pet(petId: $id) { id name status } }"
    sync_env = executor.execute(
        query,
        variables={"id": "10"},
        operation_name="GetPet",
        allowed_operation_types={OperationType.QUERY},
    )
    async_env = asyncio.run(
        executor.aexecute(
            query,
            variables={"id": "10"},
            operation_name="GetPet",
            allowed_operation_types={OperationType.QUERY},
        )
    )

    assert sync_env.ok is False
    assert async_env.ok is False
    assert sync_env.data == {"pet": {"id": "10", "name": "Milo"}}
    assert async_env.data == sync_env.data
    assert len(sync_env.graphql_errors) == 1
    assert sync_env.graphql_errors == async_env.graphql_errors
    assert sync_env.schema_fingerprint == async_env.schema_fingerprint
    assert sync_env.query_fingerprint == async_env.query_fingerprint

    # Also test pre-validated ValidatedDocument path
    doc = executor.validator.validate(
        query,
        variables={"id": "10"},
        operation_name="GetPet",
        allowed_operation_types={OperationType.QUERY},
    ).document
    assert doc is not None
    doc_env = executor.execute(doc, allowed_operation_types={OperationType.QUERY})
    assert doc_env.data == sync_env.data


def test_introspection_2018_fallback_and_atomic_catalog_refresh() -> None:
    """Introspection falls back to 2018-spec query on modern error and swaps snapshots atomically."""
    attempt_queries: list[str] = []
    current_sdl = [PETSTORE_SDL]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["query"]
        attempt_queries.append(q)
        if "specifiedByURL" in q:
            return httpx.Response(
                200,
                json={"errors": [{"message": "Cannot query field specifiedByURL"}]},
            )
        return httpx.Response(200, json=_introspection_payload(current_sdl[0]))

    sync_client, async_client = _make_mock_clients(handler)
    executor = GraphQLExecutor.from_introspection(
        "https://api.example.com/graphql",
        sync_client=sync_client,
        async_client=async_client,
    )
    assert len(attempt_queries) == 2
    old_fp = executor.catalog.schema_fingerprint

    # Atomic refresh to V2 schema
    current_sdl[0] = PETSTORE_SDL_V2
    refreshed = asyncio.run(executor.arefresh_catalog(schema_version="v2"))
    assert refreshed.schema_fingerprint != old_fp
    assert executor.catalog.schema_fingerprint == refreshed.schema_fingerprint
    assert executor.catalog.schema_version == "v2"

    # Failed refresh keeps prior snapshot intact
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    broken_exec = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=refreshed,
        sync_client=httpx.Client(transport=httpx.MockTransport(failing_handler)),
    )
    with pytest.raises(SchemaEngineError):
        broken_exec.refresh_catalog()
    assert broken_exec.catalog.schema_fingerprint == refreshed.schema_fingerprint


def test_streaming_wire_caps_and_gzip_bomb_abort() -> None:
    """Raw caps, upfront Content-Length, gzip bombs, and unsupported br encoding fail closed."""
    big_json = json.dumps({"data": {"pet": {"id": "1", "name": "A" * 10_000}}}).encode(
        "utf-8"
    )
    gzip_bomb = gzip.compress(big_json)

    mode = ["content_length"]

    def handler(_request: httpx.Request) -> httpx.Response:
        if mode[0] == "content_length":
            return httpx.Response(
                200, content=b"{}", headers={"Content-Length": "999999"}
            )
        if mode[0] == "gzip_bomb":
            # Use an unconsumed streaming ByteStream to exercise real iter_raw/aiter_raw zlib decompression caps.
            return httpx.Response(
                200,
                stream=httpx.ByteStream(gzip_bomb),
                headers={"Content-Encoding": "gzip"},
            )
        if mode[0] == "brotli":
            return httpx.Response(
                200,
                content=b"compressed",
                headers={"Content-Encoding": "br"},
            )
        return httpx.Response(200, content=big_json)

    sync_client, async_client = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        executor_limits=ExecutorLimits(max_wire_bytes=512, max_output_bytes=512),
        sync_client=sync_client,
        async_client=async_client,
    )

    q = 'query { pet(petId: "1") { id name } }'
    e1 = executor.execute(q)
    assert e1.truncated is True
    assert e1.canonical_errors[0].code == ErrorCode.RESPONSE_TRUNCATED

    mode[0] = "gzip_bomb"
    e2 = asyncio.run(executor.aexecute(q))
    assert e2.truncated is True
    assert e2.canonical_errors[0].code == ErrorCode.RESPONSE_TRUNCATED

    mode[0] = "brotli"
    e3 = executor.execute(q)
    assert e3.canonical_errors[0].code == ErrorCode.TRANSPORT_ERROR

    mode[0] = "raw_over"
    e4 = executor.execute(q)
    assert e4.truncated is True
    assert e4.canonical_errors[0].code == ErrorCode.RESPONSE_TRUNCATED


def test_iterative_json_pruning_prioritizes_errors_over_data() -> None:
    """Oversized valid responses prune iteratively into <= max_output_bytes keeping errors."""
    huge_pets = [
        {"id": str(i), "name": f"Pet-{i}-" + ("x" * 120), "status": "available"}
        for i in range(40)
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {"pets": huge_pets},
                "errors": [{"message": "Rate warning on secondary resolver"}],
            },
        )

    sync_client, _ = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        executor_limits=ExecutorLimits(max_wire_bytes=1_000_000, max_output_bytes=1024),
        sync_client=sync_client,
    )

    env = executor.execute("query { pets { id name status } }")
    assert env.truncated is True
    assert len(env.graphql_errors) == 1
    assert "Rate warning" in env.graphql_errors[0].message
    encoded = json.dumps(env.model_dump(mode="json"), separators=(",", ":")).encode(
        "utf-8"
    )
    assert len(encoded) <= 1024


def test_credential_redaction_and_callback_containment() -> None:
    """Static headers, dynamic tokens, and auth/approval exceptions never leak into output."""
    canary_static = "sk-static-canary-999999"
    canary_dynamic = "tok-dynamic-canary-777777"
    events: list[AuditEvent] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "pet": {"id": "1", "name": f"echo {canary_static} {canary_dynamic}"}
                },
                "errors": [{"message": f"Denied for Bearer {canary_dynamic}"}],
            },
        )

    sync_client, async_client = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        static_headers={"X-API-Key": canary_static},
        auth_header_provider=lambda _ctx: {"Authorization": f"Bearer {canary_dynamic}"},
        audit_hook=events.append,
        sync_client=sync_client,
        async_client=async_client,
    )

    env = asyncio.run(executor.aexecute('query { pet(petId: "1") { id name } }'))
    serialized = env.model_dump_json()
    assert canary_static not in serialized
    assert canary_dynamic not in serialized
    assert "[REDACTED]" in serialized

    # Failing auth provider is contained without leaking exception message
    def broken_auth(_ctx: ExecutionContext) -> dict[str, str]:
        raise RuntimeError(f"boom {canary_dynamic}")

    broken_exec = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        auth_header_provider=broken_auth,
        sync_client=sync_client,
    )
    err_env = broken_exec.execute('query { pet(petId: "1") { id } }')
    assert not err_env.ok
    assert err_env.canonical_errors[0].code == ErrorCode.AUTH_PROVIDER_ERROR
    assert canary_dynamic not in err_env.model_dump_json()


def test_mutations_blocked_with_zero_http_and_query_retry_with_deadline_clamp() -> None:
    """Mutations fail closed with zero HTTP calls in v1.0; queries retry within budget."""
    mutation_calls = 0

    def mutation_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal mutation_calls
        mutation_calls += 1
        return httpx.Response(200, json={"data": {"renamePet": {"id": "1"}}})

    sync_client, async_client = _make_mock_clients(mutation_handler)
    exec_v1 = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        transport_config=TransportConfig(
            max_query_retries=2,
            retry_base_delay_s=0.01,
            retry_max_delay_s=0.05,
        ),
        sync_client=sync_client,
        async_client=async_client,
    )
    mut_env = exec_v1.execute(
        'mutation { renamePet(petId: "1", name: "Bolt") { id } }'
    )
    mut_env_async = asyncio.run(
        exec_v1.aexecute('mutation { renamePet(petId: "1", name: "Bolt") { id } }')
    )
    assert mutation_calls == 0
    assert mut_env.mutation_dispatched is False
    assert mut_env.canonical_errors[0].code == ErrorCode.MUTATION_DISABLED
    assert mut_env.canonical_errors[0].category == ErrorCategory.TERMINAL
    assert mut_env_async.canonical_errors[0].code == ErrorCode.MUTATION_DISABLED

    # Query retries on transient 503 and succeeds on attempt 2
    query_calls = 0

    def query_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal query_calls
        query_calls += 1
        if query_calls == 1:
            return httpx.Response(503, headers={"Retry-After": "0.01"})
        return httpx.Response(200, json={"data": {"pet": {"id": "1"}}})

    q_sync, q_async = _make_mock_clients(query_handler)
    q_exec = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        transport_config=TransportConfig(
            max_query_retries=2,
            retry_base_delay_s=0.01,
            retry_max_delay_s=0.05,
        ),
        sync_client=q_sync,
        async_client=q_async,
    )
    q_env = q_exec.execute('query { pet(petId: "1") { id } }')
    assert query_calls == 2
    assert q_env.ok is True
    assert q_env.data == {"pet": {"id": "1"}}

    # Expired deadline returns TRANSPORT_TIMEOUT with zero HTTP calls
    before = query_calls
    expired = q_exec.execute(
        'query { pet(petId: "1") { id } }',
        execution_context=ExecutionContext(deadline_monotonic=time.monotonic() - 1.0),
    )
    assert query_calls == before
    assert expired.canonical_errors[0].code == ErrorCode.TRANSPORT_TIMEOUT


def test_pre_dispatch_approval_and_fail_closed_audit() -> None:
    """Pre-dispatch approval rejection/exception blocks HTTP; fail_closed_audit surfaces AUDIT_HOOK_FAILURE."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": {"pet": {"id": "1"}}})

    sync_client, _ = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        sync_client=sync_client,
    )

    rejected = executor.execute(
        'query { pet(petId: "1") { id } }',
        pre_dispatch_approval=lambda _doc, _ctx: False,
    )
    assert calls == 0
    assert rejected.canonical_errors[0].code == ErrorCode.MUTATION_APPROVAL_REJECTED

    def exploding_hook(_doc: Any, _ctx: Any) -> bool:
        raise RuntimeError("secret-token-12345")

    errored = executor.execute(
        'query { pet(petId: "1") { id } }',
        pre_dispatch_approval=exploding_hook,
    )
    assert calls == 0
    assert errored.canonical_errors[0].code == ErrorCode.MUTATION_APPROVAL_ERROR
    assert "secret-token-12345" not in errored.model_dump_json()

    # Fail-closed audit hook
    def broken_audit(_event: AuditEvent) -> None:
        raise RuntimeError("audit backend down")

    audited_exec = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        audit_hook=broken_audit,
        fail_closed_audit=True,
        sync_client=sync_client,
    )
    audited_env = audited_exec.execute(
        'query { pet(petId: "1") { id } }',
        pre_dispatch_approval=lambda _doc, _ctx: True,
    )
    assert not audited_env.ok
    assert any(
        e.code == ErrorCode.AUDIT_HOOK_FAILURE for e in audited_env.canonical_errors
    )


def test_execution_envelope_additive_forward_compatibility() -> None:
    """ExecutionEnvelope ignores unknown additive fields on deserialization."""
    raw = {
        "ok": True,
        "data": {"pet": {"id": "1"}},
        "schema_fingerprint": "abc",
        "future_field_v2": {"nested": True},
    }
    parsed = ExecutionEnvelope.model_validate(raw)
    assert parsed.ok is True
    assert parsed.schema_fingerprint == "abc"


def test_inline_apikey_and_digest_redaction_and_small_gzip_response() -> None:
    """Inline ApiKey/Digest credentials are scrubbed and valid small gzip responses decode cleanly."""
    payload = json.dumps(
        {
            "data": {
                "pet": {
                    "id": "1",
                    "name": "ApiKey secret-key-999999 Digest opaque-digest-888888",
                }
            }
        }
    ).encode("utf-8")
    compressed = gzip.compress(payload)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=httpx.ByteStream(compressed),
            headers={"Content-Encoding": "gzip"},
        )

    sync_client, _ = _make_mock_clients(handler)
    executor = GraphQLExecutor(
        "https://api.example.com/graphql",
        catalog=_make_catalog(),
        sync_client=sync_client,
    )
    env = executor.execute('query { pet(petId: "1") { id name } }')
    assert env.ok is True
    serialized = env.model_dump_json()
    assert "secret-key-999999" not in serialized
    assert "opaque-digest-888888" not in serialized
    assert "ApiKey [REDACTED]" in serialized
    assert "Digest [REDACTED]" in serialized
