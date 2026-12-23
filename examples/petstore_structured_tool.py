"""Per-operation GraphQL StructuredTool sample mirroring LangChain's OpenAPI pattern.

Demonstrates loading a GraphQL schema with ``langchain_graphql.schema_engine``,
validating a bound GraphQL operation + typed variables offline, and wrapping it
as a LangChain ``StructuredTool`` for ``llm.bind_tools([pet_tool])``.

Run offline (no API keys or network required):
    PYTHONPATH=src python examples/petstore_structured_tool.py --offline

Run live with LangChain + OpenAI (requires langchain-core, langchain-openai, OPENAI_API_KEY):
    PYTHONPATH=src python examples/petstore_structured_tool.py --live
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from graphql import build_schema, graphql_sync
from pydantic import BaseModel, Field

from langchain_graphql.schema_engine import (
    OperationType,
    QueryValidator,
    SchemaCatalog,
    SchemaPolicy,
)

PETSTORE_SDL = """
type Pet {
  id: ID!
  name: String!
  status: String!
  tags: [String!]!
}

type Query {
  pet(petId: ID!): Pet
  findPetsByStatus(status: String = "available"): [Pet!]!
}

type Mutation {
  deletePet(petId: ID!): Boolean!
}
"""

GET_PET_BY_ID_QUERY = """
query getPetById($petId: ID!) {
  pet(petId: $petId) {
    id
    name
    status
    tags
  }
}
"""

_PET_DATABASE: dict[str, dict[str, Any]] = {
    "10": {
        "id": "10",
        "name": "Milo",
        "status": "available",
        "tags": ["friendly", "vaccinated"],
    },
    "42": {
        "id": "42",
        "name": "Luna",
        "status": "pending",
        "tags": ["indoor"],
    },
}


class GetPetByIdArgs(BaseModel):
    """Typed tool input schema bound to the GraphQL $petId variable."""

    petId: str = Field(description="Numeric or string ID of the pet to look up.")


def build_petstore_mock_dispatcher() -> Any:
    """Build an offline in-process GraphQL dispatcher backed by graphql-core."""
    executable_schema = build_schema(PETSTORE_SDL)
    query_type = executable_schema.query_type
    assert query_type is not None

    def resolve_pet(_root: Any, _info: Any, petId: str) -> dict[str, Any] | None:
        return _PET_DATABASE.get(petId)

    def resolve_find_pets_by_status(
        _root: Any,
        _info: Any,
        status: str = "available",
    ) -> list[dict[str, Any]]:
        return [pet for pet in _PET_DATABASE.values() if pet["status"] == status]

    query_type.fields["pet"].resolve = resolve_pet
    query_type.fields["findPetsByStatus"].resolve = resolve_find_pets_by_status

    def dispatch_graphql(
        *,
        query: str,
        variables: dict[str, Any],
        operation_name: str | None,
    ) -> dict[str, Any]:
        """Execute a validated GraphQL document against the in-process Petstore schema."""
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


def build_fetch_pet_callable(
    catalog: SchemaCatalog,
    dispatch_graphql: Any,
) -> Any:
    """Create a schema-validated callable for the getPetById GraphQL operation."""
    validator = QueryValidator(catalog)

    def fetch_pet(petId: str) -> str:
        """Find pet by ID from the Petstore GraphQL API."""
        validation_result = validator.validate(
            GET_PET_BY_ID_QUERY,
            variables={"petId": petId},
            operation_name="getPetById",
            allowed_operation_types={OperationType.QUERY},
        )
        if not validation_result.valid or validation_result.document is None:
            return json.dumps(
                {
                    "ok": False,
                    "errors": [
                        error.model_dump() for error in validation_result.errors
                    ],
                },
                indent=2,
            )

        payload = dispatch_graphql(
            query=validation_result.document.normalized_ast,
            variables=dict(validation_result.document.coerced_variables),
            operation_name=validation_result.document.operation_name,
        )
        return json.dumps(payload, indent=2)

    return fetch_pet


def run_offline_demo() -> None:
    """Run an offline demonstration mirroring OpenAPISpec + APIOperation + bind_tools."""
    catalog = SchemaCatalog.from_sdl(
        PETSTORE_SDL,
        policy=SchemaPolicy(allow_mutations=False),
    )
    dispatch_graphql = build_petstore_mock_dispatcher()
    fetch_pet = build_fetch_pet_callable(catalog, dispatch_graphql)

    print("=== 1. Loaded Immutable SchemaCatalog Snapshot ===")
    print(f"schema_fingerprint : {catalog.schema_fingerprint[:16]}...")
    print(f"allow_mutations    : {catalog.policy.allow_mutations}")

    summary = catalog.reduced_operation_summary()
    print("Visible operations :", [entry.signature for entry in summary.operations])

    print("\n=== 2. Simulated LLM Tool Call: getPetById(petId='10') ===")
    simulated_tool_call = {
        "name": "getPetById",
        "args": GetPetByIdArgs(petId="10").model_dump(),
        "id": "call_pet_10",
    }
    print("Tool call :", simulated_tool_call)

    tool_output = fetch_pet(**simulated_tool_call["args"])
    print("Tool result:\n" + tool_output)


def run_live_langchain_demo(model_name: str) -> None:
    """Bind the GraphQL StructuredTool to ChatOpenAI and invoke live."""
    try:
        from langchain_core.tools import StructuredTool
        from langchain_openai import ChatOpenAI
    except ImportError as import_error:
        raise SystemExit(
            "Live mode requires langchain-core and langchain-openai. "
            "Install with: pip install langchain-core langchain-openai"
        ) from import_error

    catalog = SchemaCatalog.from_sdl(
        PETSTORE_SDL,
        policy=SchemaPolicy(allow_mutations=False),
    )
    dispatch_graphql = build_petstore_mock_dispatcher()
    fetch_pet = build_fetch_pet_callable(catalog, dispatch_graphql)

    pet_tool = StructuredTool.from_function(
        func=fetch_pet,
        name="getPetById",
        description="Find pet by ID from the Petstore GraphQL API.",
        args_schema=GetPetByIdArgs,
    )

    llm = ChatOpenAI(model=model_name, temperature=0)
    llm_with_tools = llm.bind_tools([pet_tool])

    ai_message = llm_with_tools.invoke("Can you look up pet number 10?")
    print("Model tool_calls:", ai_message.tool_calls)

    for tool_call in ai_message.tool_calls:
        if tool_call["name"] == pet_tool.name:
            tool_result = pet_tool.invoke(tool_call["args"])
            print("Executed tool output:\n" + str(tool_result))


def main() -> None:
    """Parse CLI arguments and run either the offline or live LangChain demo."""
    parser = argparse.ArgumentParser(
        description="GraphQL per-operation StructuredTool sample for LangChain.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline demo without LLM API keys (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Bind StructuredTool to ChatOpenAI and invoke live.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="ChatOpenAI model name used with --live (default: gpt-4o-mini).",
    )
    arguments = parser.parse_args()

    if arguments.live:
        run_live_langchain_demo(arguments.model)
    else:
        run_offline_demo()


if __name__ == "__main__":
    main()
