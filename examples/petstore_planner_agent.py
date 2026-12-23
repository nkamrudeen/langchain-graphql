"""End-to-end example using SchemaCatalog.from_sdl_file + GraphQLExecutor + GraphQLToolkit + Planner/Controller Agent.

Run offline (uses in-process httpx.MockTransport + deterministic fake LLM, zero API keys):
    PYTHONPATH=src python examples/petstore_planner_agent.py --offline

Run live with OpenAI (requires langchain-openai and OPENAI_API_KEY):
    PYTHONPATH=src python examples/petstore_planner_agent.py --live
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from graphql import build_schema, graphql_sync
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field

from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import create_graphql_planner_agent
from langchain_graphql.schema_engine import SchemaCatalog, SchemaPolicy

SCHEMA_PATH = Path(__file__).with_name("petstore.graphql")


def build_offline_mock_clients(sdl_text: str) -> tuple[httpx.Client, httpx.AsyncClient]:
    """Build an in-process GraphQL mock transport backed by graphql-core."""
    executable_schema = build_schema(sdl_text)
    owners = {
        "o1": {"id": "o1", "name": "Ada Lovelace"},
        "o2": {"id": "o2", "name": "Grace Hopper"},
    }
    pets = {
        "10": {"id": "10", "name": "Milo", "status": "available", "owner_id": "o1"},
        "42": {"id": "42", "name": "Luna", "status": "pending", "owner_id": "o2"},
        "99": {"id": "99", "name": "Nova", "status": "available", "owner_id": "o1"},
    }

    assert executable_schema.query_type is not None
    executable_schema.query_type.fields["pet"].resolve = lambda _root, _info, petId: (
        pets.get(petId)
    )
    executable_schema.query_type.fields["findPetsByStatus"].resolve = (
        lambda _root, _info, status="available": [
            pet for pet in pets.values() if pet["status"] == status
        ]
    )
    pet_type = executable_schema.get_type("Pet")
    owner_type = executable_schema.get_type("Owner")
    pet_type.fields["owner"].resolve = (  # type: ignore[union-attr]
        lambda pet, _info: owners[pet["owner_id"]]
    )
    owner_type.fields["pets"].resolve = (  # type: ignore[union-attr]
        lambda owner, _info: [
            pet for pet in pets.values() if pet["owner_id"] == owner["id"]
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        result = graphql_sync(
            executable_schema,
            body["query"],
            variable_values=body.get("variables"),
            operation_name=body.get("operationName"),
        )
        envelope: dict[str, Any] = {"data": result.data}
        if result.errors:
            envelope["errors"] = [{"message": err.message} for err in result.errors]
        return httpx.Response(200, json=envelope)

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport), httpx.AsyncClient(transport=transport)


class OfflineDemoChatModel(BaseChatModel):
    """Deterministic fake tool-calling chat model for offline demonstrations."""

    responses: list[AIMessage]
    call_index: int = Field(default=0)

    @property
    def _llm_type(self) -> str:
        return "offline-demo-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        del tools, tool_choice, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        index = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])


def run_demo(*, live: bool, model_name: str, endpoint_url: str) -> None:
    """Run both per-operation StructuredTool and Planner/Controller LangGraph agent."""
    catalog = SchemaCatalog.from_sdl_file(
        SCHEMA_PATH,
        policy=SchemaPolicy(
            allow_mutations=False,
            query_denylist=frozenset({"secretAdminAudit"}),
        ),
    )

    if live:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise SystemExit(
                "Live mode requires langchain-openai: pip install langchain-openai"
            ) from exc

        executor = GraphQLExecutor(endpoint=endpoint_url, catalog=catalog)
        llm: BaseChatModel = ChatOpenAI(model=model_name, temperature=0)
    else:
        sync_client, async_client = build_offline_mock_clients(
            SCHEMA_PATH.read_text(encoding="utf-8")
        )
        executor = GraphQLExecutor(
            endpoint=endpoint_url,
            catalog=catalog,
            sync_client=sync_client,
            async_client=async_client,
        )
        llm = OfflineDemoChatModel(
            responses=[
                # 1. Planner plans discovery + query
                AIMessage(
                    content="Inspect Pet type, then query findPetsByStatus(status='available')."
                ),
                # 2. Controller inspects Pet and executes query
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "inspect_type",
                            "args": {"type_name": "Pet"},
                            "id": "tc_1",
                        },
                        {
                            "name": "execute_query",
                            "args": {
                                "query": 'query { findPetsByStatus(status: "available") { id name status owner { name } } }'
                            },
                            "id": "tc_2",
                        },
                    ],
                ),
                # 3. Controller hands off compact summary to Planner
                AIMessage(content="Retrieved all available pets."),
                # 4. Terminal zero-tool synthesis produces grounded final answer
                AIMessage(
                    content="Available pets: Milo (id 10, owner Ada Lovelace) and Nova (id 99, owner Ada Lovelace)."
                ),
            ]
        )

    # Dynamic toolkit: list_operations, inspect_type, execute_query (no URL/auth args)
    toolkit = GraphQLToolkit(executor=executor)

    # Pattern 1: Single per-operation typed StructuredTool (mirrors APIOperation + bind_tools)
    pet_tool = toolkit.operation_tool(
        "pet",
        selection_set="id name status",
        name="getPetById",
        description="Find pet by ID from the Petstore GraphQL API.",
    )
    print("=== Pattern 1: Per-Operation Typed StructuredTool ===")
    print("Tool schema:", pet_tool.get_input_schema().model_json_schema()["properties"])
    print("Direct tool result:", pet_tool.invoke({"petId": "10"}))

    # Pattern 2: Hierarchical LangGraph Planner + Controller workflow
    agent = create_graphql_planner_agent(model=llm, toolkit=toolkit)
    response = agent.invoke("Find all available pets and list their names.")

    print("\n=== Pattern 2: Planner + Controller LangGraph Agent ===")
    print("Status :", response.status)
    print("Answer :", response.answer)
    print("Traces :", [trace.model_dump() for trace in response.execution_traces])


def main() -> None:
    """Parse CLI args and run offline or live demo."""
    parser = argparse.ArgumentParser(
        description="Complete langchain-graphql + LangGraph Planner/Controller example."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="Run offline mock demo (default)."
    )
    mode.add_argument(
        "--live", action="store_true", help="Run live against ChatOpenAI + endpoint."
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="ChatOpenAI model name.")
    parser.add_argument(
        "--endpoint",
        default="https://api.petstore.example/graphql",
        help="GraphQL HTTPS endpoint URL.",
    )
    args = parser.parse_args()
    run_demo(live=args.live, model_name=args.model, endpoint_url=args.endpoint)


if __name__ == "__main__":
    main()
