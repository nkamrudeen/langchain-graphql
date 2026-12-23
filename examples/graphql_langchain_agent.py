"""Dynamic GraphQL explorer tools and LangGraph Agent sample (read-only v1.0).

Demonstrates wiring ``langchain_graphql.schema_engine`` progressive discovery
(``list_operations``, ``inspect_type``) and AST-validated read-only execution
(``execute_query``) into a LangChain / LangGraph tool-calling agent, mirroring
``OpenAPIToolkit``.

Run offline (deterministic multi-step agent trace, no API keys required):
    PYTHONPATH=src python examples/graphql_langchain_agent.py --offline

Run live with LangGraph + OpenAI (requires langchain-core, langgraph, langchain-openai):
    PYTHONPATH=src python examples/graphql_langchain_agent.py --live
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from graphql import build_schema, graphql_sync
from pydantic import BaseModel, Field

from langchain_graphql.schema_engine import (
    AuditEvent,
    OperationType,
    QueryValidator,
    SchemaCatalog,
    SchemaEngineError,
    SchemaPolicy,
)

PETSTORE_SDL = """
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
  findPetsByStatus(status: String = "available"): [Pet!]!
  secretAdminAudit: String!
}

type Mutation {
  adoptPet(petId: ID!, ownerName: String!): Pet
  deletePet(petId: ID!): Boolean!
}
"""

_OWNERS: dict[str, dict[str, Any]] = {
    "owner-1": {"id": "owner-1", "name": "Ada Lovelace"},
    "owner-2": {"id": "owner-2", "name": "Grace Hopper"},
}

_PETS: dict[str, dict[str, Any]] = {
    "10": {"id": "10", "name": "Milo", "status": "available", "owner_id": "owner-1"},
    "42": {"id": "42", "name": "Luna", "status": "pending", "owner_id": "owner-2"},
}


class ListOperationsArgs(BaseModel):
    """Input schema for progressive root query listing."""

    operation_type: str = Field(
        default="query",
        description="Filter read-only query operations ('query' or 'all').",
    )
    search: str | None = Field(
        default=None,
        description="Optional case-insensitive substring filter.",
    )
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=50)


class InspectTypeArgs(BaseModel):
    """Input schema for cycle-free depth-1 GraphQL type inspection."""

    type_name: str = Field(description="GraphQL type name to inspect (e.g., 'Pet').")
    field_filter: str | None = Field(
        default=None,
        description="Optional case-insensitive substring filter over type members.",
    )


class ExecuteGraphQLArgs(BaseModel):
    """Input schema for AST-validated GraphQL execution (zero URL or auth fields)."""

    query: str = Field(description="GraphQL document text.")
    variables: dict[str, Any] | None = Field(
        default=None,
        description="Optional GraphQL variables mapping.",
    )
    operation_name: str | None = Field(
        default=None,
        description="Optional operation name when document defines multiple operations.",
    )


def build_petstore_catalog(
    *,
    audit_events: list[AuditEvent] | None = None,
) -> SchemaCatalog:
    """Load the Petstore SDL with read-only security policy hiding admin queries."""

    def record_audit(event: AuditEvent) -> None:
        if audit_events is not None:
            audit_events.append(event)

    return SchemaCatalog.from_sdl(
        PETSTORE_SDL,
        policy=SchemaPolicy(
            allow_mutations=False,
            query_denylist=frozenset({"secretAdminAudit"}),
        ),
        audit_hook=record_audit if audit_events is not None else None,
    )


def build_in_process_petstore_dispatcher() -> Callable[..., dict[str, Any]]:
    """Build an offline GraphQL execution dispatcher backed by graphql-core."""
    executable_schema = build_schema(PETSTORE_SDL)
    query_type = executable_schema.query_type
    mutation_type = executable_schema.mutation_type
    pet_type = executable_schema.get_type("Pet")
    owner_type = executable_schema.get_type("Owner")
    assert query_type is not None and mutation_type is not None

    def resolve_pet(_root: Any, _info: Any, petId: str) -> dict[str, Any] | None:
        return _PETS.get(petId)

    def resolve_find_pets(
        _root: Any,
        _info: Any,
        status: str = "available",
    ) -> list[dict[str, Any]]:
        return [pet for pet in _PETS.values() if pet["status"] == status]

    def resolve_adopt_pet(
        _root: Any,
        _info: Any,
        petId: str,
        ownerName: str,
    ) -> dict[str, Any] | None:
        pet_record = _PETS.get(petId)
        if pet_record is None:
            return None
        new_owner_id = f"owner-{len(_OWNERS) + 1}"
        _OWNERS[new_owner_id] = {"id": new_owner_id, "name": ownerName}
        pet_record["status"] = "adopted"
        pet_record["owner_id"] = new_owner_id
        return pet_record

    query_type.fields["pet"].resolve = resolve_pet
    query_type.fields["findPetsByStatus"].resolve = resolve_find_pets
    mutation_type.fields["adoptPet"].resolve = resolve_adopt_pet
    pet_type.fields["owner"].resolve = (  # type: ignore[union-attr]
        lambda pet, _info: _OWNERS[pet["owner_id"]]
    )
    owner_type.fields["pets"].resolve = (  # type: ignore[union-attr]
        lambda owner, _info: [
            pet for pet in _PETS.values() if pet["owner_id"] == owner["id"]
        ]
    )

    def dispatch_graphql(
        *,
        query: str,
        variables: dict[str, Any],
        operation_name: str | None,
    ) -> dict[str, Any]:
        """Run the validated query against the offline Petstore schema."""
        execution_result = graphql_sync(
            executable_schema,
            query,
            variable_values=variables,
            operation_name=operation_name,
        )
        envelope: dict[str, Any] = {"data": execution_result.data}
        if execution_result.errors:
            envelope["errors"] = [
                {"message": error.message} for error in execution_result.errors
            ]
        return envelope

    return dispatch_graphql


def build_tool_handlers(
    *,
    catalog: SchemaCatalog,
    dispatch_graphql: Callable[..., dict[str, Any]],
    audit_events: list[AuditEvent] | None = None,
) -> dict[str, Callable[..., str]]:
    """Build framework-agnostic handlers for progressive discovery and AST-gated read-only queries."""

    def record_audit(event: AuditEvent) -> None:
        if audit_events is not None:
            audit_events.append(event)

    validator = QueryValidator(
        catalog,
        audit_hook=record_audit if audit_events is not None else None,
    )

    def list_operations(
        operation_type: str = "query",
        search: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> str:
        """List permitted root GraphQL queries with pagination."""
        try:
            page = catalog.list_operations(
                operation_type=operation_type,
                search=search,
                offset=offset,
                limit=limit,
            )
            return page.model_dump_json(indent=2)
        except SchemaEngineError as engine_error:
            return json.dumps({"ok": False, "error": engine_error.error.model_dump()})

    def inspect_type(type_name: str, field_filter: str | None = None) -> str:
        """Inspect a GraphQL type at depth 1 (cycle-free) respecting security policies."""
        try:
            view = catalog.inspect_type(type_name, field_filter=field_filter)
            return view.model_dump_json(indent=2)
        except SchemaEngineError as engine_error:
            return json.dumps({"ok": False, "error": engine_error.error.model_dump()})

    def execute_query(
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
    ) -> str:
        """Validate and execute a read-only GraphQL query (mutations disabled in v1.0)."""
        verdict = validator.validate(
            query,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types={OperationType.QUERY},
        )
        if not verdict.valid or verdict.document is None:
            return json.dumps(
                {
                    "ok": False,
                    "errors": [error.model_dump() for error in verdict.errors],
                },
                indent=2,
            )
        payload = dispatch_graphql(
            query=verdict.document.normalized_ast,
            variables=dict(verdict.document.coerced_variables),
            operation_name=verdict.document.operation_name,
        )
        return json.dumps({"ok": True, "untrusted_data": payload}, indent=2)

    return {
        "list_operations": list_operations,
        "inspect_type": inspect_type,
        "execute_query": execute_query,
    }


def build_graphql_langchain_tools(
    *,
    catalog: SchemaCatalog,
    dispatch_graphql: Callable[..., dict[str, Any]],
    audit_events: list[AuditEvent] | None = None,
) -> list[Any]:
    """Wrap the progressive discovery and read-only execution handlers as LangChain StructuredTools."""
    from langchain_core.tools import StructuredTool

    handlers = build_tool_handlers(
        catalog=catalog,
        dispatch_graphql=dispatch_graphql,
        audit_events=audit_events,
    )
    return [
        StructuredTool.from_function(
            func=handlers["list_operations"],
            name="list_operations",
            description="List available read-only GraphQL root queries with optional filtering.",
            args_schema=ListOperationsArgs,
        ),
        StructuredTool.from_function(
            func=handlers["inspect_type"],
            name="inspect_type",
            description="Inspect fields of a GraphQL type at depth 1 (cycle-free).",
            args_schema=InspectTypeArgs,
        ),
        StructuredTool.from_function(
            func=handlers["execute_query"],
            name="execute_query",
            description="Execute a validated read-only GraphQL query.",
            args_schema=ExecuteGraphQLArgs,
        ),
    ]


def run_offline_agent_trace() -> None:
    """Simulate a full multi-step GraphQL agent workflow offline using schema_engine."""
    audit_events: list[AuditEvent] = []
    catalog = build_petstore_catalog(audit_events=audit_events)
    dispatch_graphql = build_in_process_petstore_dispatcher()
    handlers = build_tool_handlers(
        catalog=catalog,
        dispatch_graphql=dispatch_graphql,
        audit_events=audit_events,
    )

    print("=== Step 1 (Planner): Reduced Operation Summary ===")
    summary = catalog.reduced_operation_summary()
    print(
        f"Total permitted operations: {summary.total_operations} "
        f"(truncated={summary.truncated})"
    )
    for operation in summary.operations:
        print(f"  - {operation.operation_type}: {operation.signature}")

    print("\n=== Step 2 (Controller): Inspect Cyclic Types at Depth 1 ===")
    print("Pet view:", handlers["inspect_type"](type_name="Pet"))
    print("Owner view:", handlers["inspect_type"](type_name="Owner"))

    print("\n=== Step 3 (Security Guard): Blocked Denied Query & Mutation ===")
    denied_query_output = handlers["execute_query"](query="query { secretAdminAudit }")
    print("Denied root query response:", denied_query_output)

    blocked_mutation_output = handlers["execute_query"](
        query='mutation { adoptPet(petId: "10", ownerName: "Mallory") { id } }'
    )
    print("Blocked mutation response:", blocked_mutation_output)

    print("\n=== Step 4 (Controller): Validated Query Execution ===")
    query_output = handlers["execute_query"](
        query="""
        query FindAvailable($status: String!) {
          findPetsByStatus(status: $status) {
            id
            name
            status
            owner {
              name
            }
          }
        }
        """,
        variables={"status": "available"},
        operation_name="FindAvailable",
    )
    print("Query result:", query_output)

    print("\n=== Step 5 (Audit Trail) ===")
    for event in audit_events:
        print(
            f"  - {event.event_type} | op={event.operation_name} "
            f"| errors={event.error_codes}"
        )


def run_live_langgraph_agent(model_name: str, question: str) -> None:
    """Run a live LangGraph tool-calling agent over the Petstore GraphQL schema."""
    try:
        from langchain_openai import ChatOpenAI
        from langgraph.prebuilt import create_react_agent
    except ImportError as import_error:
        raise SystemExit(
            "Live agent mode requires langchain-core, langgraph, and langchain-openai. "
            "Install with: pip install langchain-core langgraph langchain-openai"
        ) from import_error

    catalog = build_petstore_catalog()
    dispatch_graphql = build_in_process_petstore_dispatcher()
    tools = build_graphql_langchain_tools(
        catalog=catalog,
        dispatch_graphql=dispatch_graphql,
    )

    summary = catalog.reduced_operation_summary()
    operation_lines = "\n".join(f"- {op.signature}" for op in summary.operations)
    system_prompt = (
        "You are a GraphQL API assistant. Use inspect_type to verify exact field names "
        "before querying, and execute read-only queries with execute_query.\n"
        f"Permitted operations ({summary.total_operations} total, truncated={summary.truncated}):\n"
        f"{operation_lines}"
    )

    llm = ChatOpenAI(model=model_name, temperature=0)
    agent = create_react_agent(model=llm, tools=tools, prompt=system_prompt)
    result = agent.invoke({"messages": [("user", question)]})
    print(result["messages"][-1].content)


def main() -> None:
    """Parse CLI arguments and run either the offline trace or live LangGraph agent."""
    parser = argparse.ArgumentParser(
        description="Dynamic GraphQL tools and LangGraph Agent sample.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline multi-step agent trace (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run live LangGraph agent with ChatOpenAI.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="ChatOpenAI model name for --live mode (default: gpt-4o-mini).",
    )
    parser.add_argument(
        "--question",
        default="Find all available pets along with their owner's name.",
        help="Natural-language prompt for --live mode.",
    )
    arguments = parser.parse_args()

    if arguments.live:
        run_live_langgraph_agent(arguments.model, arguments.question)
    else:
        run_offline_agent_trace()


if __name__ == "__main__":
    main()
