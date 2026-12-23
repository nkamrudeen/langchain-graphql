"""Comprehensive offline unit tests for langchain_graphql.gql_toolkit."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from graphql import build_schema, graphql_sync
from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from pydantic import ValidationError

import langchain_graphql
import langchain_graphql.gql_toolkit as gql_toolkit_pkg
from langchain_graphql.gql_executor import ExecutionContext, GraphQLExecutor
from langchain_graphql.gql_toolkit import (
    ErrorCode,
    GraphQLOperation,
    GraphQLToolkit,
)
from langchain_graphql.gql_toolkit.tools import ExecuteGraphQLMutationTool
from langchain_graphql.schema_engine import OperationType, SchemaCatalog, SchemaPolicy

PETSTORE_SDL = """
input PetFilter {
  status: String!
  limit: Int
}

type Owner {
  id: ID!
  name: String!
  pets: [Pet!]!
}

type Pet {
  id: ID!
  name: String!
  status: String!
  owner: Owner!
}

type Query {
  pet(petId: ID!): Pet
  searchPets(filter: PetFilter!): [Pet!]!
  secretAdmin: String!
}

type Mutation {
  renamePet(petId: ID!, name: String!): Pet
}
"""


def _build_in_process_executor(
    *,
    seen_contexts: list[ExecutionContext] | None = None,
) -> GraphQLExecutor:
    executable_schema = build_schema(PETSTORE_SDL)
    pets = {
        "10": {"id": "10", "name": "Milo", "status": "available"},
        "42": {"id": "42", "name": "Luna", "status": "pending"},
    }
    owner = {"id": "o1", "name": "Ada"}

    assert executable_schema.query_type is not None
    assert executable_schema.mutation_type is not None
    executable_schema.query_type.fields["pet"].resolve = lambda _root, _info, petId: (
        pets.get(petId)
    )
    executable_schema.query_type.fields["searchPets"].resolve = (
        lambda _root, _info, filter: [
            p for p in pets.values() if p["status"] == filter["status"]
        ][: filter.get("limit")]
    )

    def _rename(_root: Any, _info: Any, petId: str, name: str) -> dict[str, Any] | None:
        if petId in pets:
            pets[petId]["name"] = name
            return pets[petId]
        return None

    executable_schema.mutation_type.fields["renamePet"].resolve = _rename
    pet_type = executable_schema.get_type("Pet")
    pet_type.fields["owner"].resolve = lambda _p, _i: owner  # type: ignore[union-attr]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        res = graphql_sync(
            executable_schema,
            body["query"],
            variable_values=body.get("variables"),
            operation_name=body.get("operationName"),
        )
        payload: dict[str, Any] = {"data": res.data}
        if res.errors:
            payload["errors"] = [{"message": e.message} for e in res.errors]
        return httpx.Response(200, json=payload)

    def auth_provider(ctx: ExecutionContext) -> dict[str, str]:
        if seen_contexts is not None:
            seen_contexts.append(ctx)
        return {"Authorization": f"Bearer tenant-{ctx.tenant_id or 'anon'}"}

    transport = httpx.MockTransport(handler)
    catalog = SchemaCatalog.from_sdl(
        PETSTORE_SDL,
        policy=SchemaPolicy(
            allow_mutations=False,
            query_denylist=frozenset({"secretAdmin"}),
        ),
    )
    return GraphQLExecutor(
        "https://api.petstore.example/graphql",
        catalog=catalog,
        auth_header_provider=auth_provider,
        sync_client=httpx.Client(transport=transport),
        async_client=httpx.AsyncClient(transport=transport),
    )


def test_toolkit_tool_manifest_and_zero_url_auth_schema_fields() -> None:
    """Default toolkit exposes read-only BaseTools with no URL/auth args and omits execute_mutation & validate_query."""
    executor = _build_in_process_executor()
    toolkit = GraphQLToolkit(executor=executor)
    assert isinstance(toolkit, BaseToolkit)
    assert toolkit.allow_mutations is False
    assert "ExecuteGraphQLMutationTool" not in langchain_graphql.__all__
    assert "ExecuteGraphQLMutationTool" not in gql_toolkit_pkg.__all__

    tools = toolkit.get_tools()
    tool_names = [t.name for t in tools]
    assert tool_names == ["list_operations", "inspect_type", "execute_query"]

    forbidden = {"url", "endpoint", "headers", "authorization", "token", "api_key"}
    for tool in tools:
        assert isinstance(tool, BaseTool)
        schema_props = set(
            tool.get_input_schema().model_json_schema().get("properties", {})
        )
        assert schema_props.isdisjoint(forbidden)

    # Optional validate_query opt-in
    toolkit_val = GraphQLToolkit(executor=executor, include_validate_tool=True)
    assert "validate_query" in [t.name for t in toolkit_val.get_tools()]

    # Planner tools have zero execution tools
    assert [t.name for t in toolkit.get_planner_tools()] == ["list_operations"]


def test_mutations_disabled_and_catalog_mismatch_fails_closed() -> None:
    """Mutations cannot be enabled in v1.0 across policy, tools, or GraphQLOperation; mismatched catalog fails."""
    with pytest.raises(ValidationError, match="mutations are disabled"):
        SchemaPolicy(allow_mutations=True)

    executor = _build_in_process_executor()

    with pytest.raises(ValidationError, match=r"disabled in langchain-graphql v1\.0"):
        ExecuteGraphQLMutationTool(executor=executor)

    with pytest.raises(ValueError, match="mutations are disabled"):
        GraphQLOperation.from_schema(
            executor.catalog,
            field="renamePet",
            operation_type=OperationType.MUTATION,
        )

    with pytest.raises(ValueError, match="mutations are disabled"):
        GraphQLOperation.from_document(
            executor.catalog,
            'mutation { renamePet(petId: "10", name: "Rex") { id } }',
        )

    # Mismatched catalog fails closed
    other_catalog = SchemaCatalog.from_sdl("type Query { ping: String }")
    with pytest.raises(ValueError, match="mismatch"):
        GraphQLToolkit(executor=executor, catalog=other_catalog)


def test_execute_query_blocks_mutations_in_v1() -> None:
    """execute_query strictly blocks mutations offline with MUTATION_DISABLED."""
    executor = _build_in_process_executor()
    toolkit = GraphQLToolkit(executor=executor)
    tools_by_name = {t.name: t for t in toolkit.get_tools()}
    assert "execute_mutation" not in tools_by_name

    q_tool = tools_by_name["execute_query"]
    msg = q_tool.invoke(
        {
            "name": "execute_query",
            "args": {
                "query": 'mutation { renamePet(petId: "10", name: "Rex") { id } }'
            },
            "id": "call_1",
            "type": "tool_call",
        }
    )
    parsed = json.loads(msg.content)
    assert parsed["ok"] is False
    assert parsed["errors"][0]["code"] == ErrorCode.MUTATION_DISABLED

    async_msg = asyncio.run(
        q_tool.ainvoke(
            {
                "name": "execute_query",
                "args": {
                    "query": 'mutation { renamePet(petId: "10", name: "Rex") { id } }'
                },
                "id": "call_2",
                "type": "tool_call",
            }
        )
    )
    async_parsed = json.loads(async_msg.content)
    assert async_parsed["ok"] is False
    assert async_parsed["errors"][0]["code"] == ErrorCode.MUTATION_DISABLED


def test_runnable_config_translation_and_secret_rejection() -> None:
    """Opaque tenant_id propagates to ExecutionContext while raw secrets in RunnableConfig fail closed."""
    seen: list[ExecutionContext] = []
    executor = _build_in_process_executor(seen_contexts=seen)
    toolkit = GraphQLToolkit(executor=executor)
    q_tool = {t.name: t for t in toolkit.get_tools()}["execute_query"]

    ok_msg = q_tool.invoke(
        {
            "name": "execute_query",
            "args": {"query": 'query { pet(petId: "10") { id name } }'},
            "id": "call_ok",
            "type": "tool_call",
        },
        config={"configurable": {"tenant_id": "acme-42", "correlation_id": "corr-1"}},
    )
    assert json.loads(ok_msg.content)["ok"] is True
    assert seen[-1].tenant_id == "acme-42"
    assert seen[-1].correlation_id == "corr-1"

    # Raw secret in RunnableConfig fails closed before network dispatch
    before = len(seen)
    bad_msg = q_tool.invoke(
        {
            "name": "execute_query",
            "args": {"query": 'query { pet(petId: "10") { id name } }'},
            "id": "call_bad",
            "type": "tool_call",
        },
        config={"configurable": {"authorization": "Bearer secret-should-fail"}},
    )
    bad_parsed = json.loads(bad_msg.content)
    assert bad_parsed["ok"] is False
    assert bad_parsed["errors"][0]["code"] == ErrorCode.AUTH_PROVIDER_ERROR
    assert len(seen) == before


def test_discovery_tools_sync_and_async_parity() -> None:
    """list_operations and inspect_type produce identical clean JSON over _run and _arun."""
    executor = _build_in_process_executor()
    toolkit = GraphQLToolkit(executor=executor, include_validate_tool=True)
    tools = {t.name: t for t in toolkit.get_tools()}

    list_sync = tools["list_operations"].invoke({"operation_type": "query"})
    list_async = asyncio.run(
        tools["list_operations"].ainvoke({"operation_type": "query"})
    )
    assert list_sync == list_async
    assert "secretAdmin" not in list_sync

    inspect_sync = tools["inspect_type"].invoke({"type_name": "Pet"})
    inspect_async = asyncio.run(tools["inspect_type"].ainvoke({"type_name": "Pet"}))
    assert inspect_sync == inspect_async
    assert json.loads(inspect_sync)["untrusted_data"]["name"] == "Pet"

    val_sync = tools["validate_query"].invoke(
        {"query": 'query { pet(petId: "10") { id } }'}
    )
    val_async = asyncio.run(
        tools["validate_query"].ainvoke({"query": 'query { pet(petId: "10") { id } }'})
    )
    assert val_sync == val_async
    assert json.loads(val_sync)["ok"] is True


def test_graphql_operation_structured_tool_for_bind_tools() -> None:
    """GraphQLOperation synthesizes typed Pydantic args_schema and runs sync/async StructuredTool."""
    executor = _build_in_process_executor()
    toolkit = GraphQLToolkit(executor=executor)

    # 1. Extract from schema root field (default scalar selection set)
    pet_op = GraphQLOperation.from_schema(
        executor.catalog,
        field="pet",
        selection_set="id name status",
        name="getPetById",
        description="Find pet by ID from Petstore GraphQL API.",
    )
    pet_tool = pet_op.to_tool(executor=executor)
    assert isinstance(pet_tool, StructuredTool)
    assert pet_tool.name == "getPetById"

    json_schema = pet_tool.get_input_schema().model_json_schema()
    assert "petId" in json_schema["properties"]
    assert "petId" in json_schema["required"]
    assert "url" not in json_schema["properties"]

    sync_out = pet_tool.invoke({"petId": "10"})
    async_out = asyncio.run(pet_tool.ainvoke({"petId": "10"}))
    assert sync_out == async_out
    assert json.loads(sync_out)["untrusted_data"]["pet"]["name"] == "Milo"

    # 2. Extract complex InputObject operation via toolkit.operation_tool
    search_tool = toolkit.operation_tool(
        "searchPets",
        selection_set="id name",
        name="searchPetsByFilter",
    )
    search_msg = search_tool.invoke(
        {
            "name": "searchPetsByFilter",
            "args": {"filter": {"status": "available", "limit": 5}},
            "id": "call_search",
            "type": "tool_call",
        }
    )
    parsed = json.loads(search_msg.content)
    assert parsed["ok"] is True
    assert parsed["untrusted_data"]["searchPets"][0]["name"] == "Milo"

    # 3. Denied root field rejected at GraphQLOperation creation
    with pytest.raises(ValueError, match="denied"):
        GraphQLOperation.from_schema(executor.catalog, field="secretAdmin")

    # 4. Invalid GraphQL identifier name rejected in from_schema
    with pytest.raises(ValueError, match="valid GraphQL identifier"):
        GraphQLOperation.from_schema(
            executor.catalog,
            field="pet",
            name="badName { secretAdmin }",
        )

    # 5. Oversized document rejected via bounded QueryValidator before AST parsing
    huge_doc = "query { " + (" " * 40_000) + 'pet(petId: "10") { id } }'
    with pytest.raises(ValueError, match="QUERY_LIMIT_EXCEEDED"):
        toolkit.document_tool(huge_doc)
