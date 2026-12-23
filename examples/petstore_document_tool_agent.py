"""Example: Bind a custom user-authored GraphQL document as a typed LangChain StructuredTool
and run a LangGraph Planner + Controller agent over the same GraphQLToolkit.

Run offline (uses in-process httpx.MockTransport + deterministic fake LLM, zero API keys):
    PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline

Run live with OpenAI (requires langchain-openai and OPENAI_API_KEY):
    PYTHONPATH=src python examples/petstore_document_tool_agent.py --live --endpoint https://your-api.example/graphql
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

# Custom user-authored GraphQL document with nested fields & typed variables.
USER_AVAILABLE_PETS_DOCUMENT = """
query GetPetsByStatusWithOwner($status: String!) {
  findPetsByStatus(status: $status) {
    id
    name
    status
    owner {
      id
      name
    }
  }
}
"""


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
    """Deterministic fake tool-calling chat model for offline runs."""

    responses: list[AIMessage]
    call_index: int = Field(default=0)

    @property
    def _llm_type(self) -> str:
        return "offline-user-doc-chat"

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
    """Bind a custom user GraphQL document as a StructuredTool and run the agent."""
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
                # 1. Planner plans query
                AIMessage(
                    content="Query findPetsByStatus for available pets and their owners."
                ),
                # 2. Controller executes query
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute_query",
                            "args": {
                                "query": USER_AVAILABLE_PETS_DOCUMENT,
                                "variables": {"status": "available"},
                                "operation_name": "GetPetsByStatusWithOwner",
                            },
                            "id": "tc_doc_1",
                        }
                    ],
                ),
                # 3. Controller hands off compact summary
                AIMessage(content="Fetched available pets with owners."),
                # 4. Terminal zero-tool synthesis
                AIMessage(
                    content="Available pets are Milo (owned by Ada Lovelace) and Nova (owned by Ada Lovelace)."
                ),
            ]
        )

    toolkit = GraphQLToolkit(executor=executor)

    # 1. Wrap the custom user GraphQL document as a typed LangChain StructuredTool
    pets_by_status_tool = toolkit.document_tool(
        USER_AVAILABLE_PETS_DOCUMENT,
        operation_name="GetPetsByStatusWithOwner",
        name="get_pets_by_status",
        description="Fetch pets matching a status along with their owner details.",
    )

    print("=== 1. Custom User Document -> Typed StructuredTool ===")
    print(
        "Synthesized args_schema:",
        pets_by_status_tool.get_input_schema().model_json_schema()["properties"],
    )
    print(
        "Tool execution result:",
        pets_by_status_tool.invoke({"status": "available"}),
    )

    # 2. Or bind the tool directly to an LLM:
    #    llm_with_tools = llm.bind_tools([pets_by_status_tool])
    #    ai_msg = llm_with_tools.invoke("List all available pets and their owners.")

    # 3. Run the hierarchical LangGraph Planner + Controller agent over the same toolkit
    agent = create_graphql_planner_agent(model=llm, toolkit=toolkit)
    response = agent.invoke("Find all available pets and list their names and owners.")

    print("\n=== 2. Planner + Controller LangGraph Agent ===")
    print("Status :", response.status)
    print("Answer :", response.answer)
    print("Traces :", [trace.model_dump() for trace in response.execution_traces])


def main() -> None:
    """Parse CLI args and run offline or live user-document demo."""
    parser = argparse.ArgumentParser(
        description="User-authored GraphQL document + LangGraph Planner/Controller example."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="Run offline demo (default)."
    )
    mode.add_argument(
        "--live", action="store_true", help="Run live with ChatOpenAI + endpoint."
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
