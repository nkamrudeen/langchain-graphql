"""Minimal Petstore GraphQL quickstart showing operation_tool and Planner/Controller agent.

Requires `langchain-openai`, `OPENAI_API_KEY`, and a live Petstore GraphQL endpoint:
    PYTHONPATH=src python examples/petstore_quickstart.py
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import create_graphql_planner_agent
from langchain_graphql.schema_engine import SchemaCatalog, SchemaPolicy

# 1. Load schema from SDL file (read-only in v1.0; hide admin queries)
catalog = SchemaCatalog.from_sdl_file(
    "examples/petstore.graphql",
    policy=SchemaPolicy(
        allow_mutations=False,
        query_denylist=frozenset({"secretAdminAudit"}),
    ),
)

# 2. Pin the GraphQL endpoint & optional caller-configured auth headers
executor = GraphQLExecutor(
    endpoint="https://api.petstore.example/graphql",
    catalog=catalog,
    static_headers={"Authorization": "Bearer <your-token>"},
)

# 3. Create the LangChain BaseToolkit (list_operations, inspect_type, execute_query)
toolkit = GraphQLToolkit(executor=executor)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- Option A: Per-operation typed StructuredTool + llm.bind_tools(...) ---
pet_tool = toolkit.operation_tool(
    "pet",
    selection_set="id name status",
    name="getPetById",
    description="Find pet by ID from the Petstore GraphQL API.",
)
llm_with_tools = llm.bind_tools([pet_tool])
ai_msg = llm_with_tools.invoke("Can you look up pet number 10?")
print(ai_msg.tool_calls)
# [{'name': 'getPetById', 'args': {'petId': '10'}, 'id': '...'}]

# --- Option B: Hierarchical LangGraph Planner + Controller Agent ---
agent = create_graphql_planner_agent(model=llm, toolkit=toolkit)
response = agent.invoke("Find all available pets and list their names.")
print(response.status)  # "completed"
print(response.answer)  # Grounded answer synthesized from GraphQL data
print(response.execution_traces)  # Compact query/latency/fingerprint metadata
