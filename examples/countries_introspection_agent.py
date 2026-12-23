"""Live Countries GraphQL API example using introspection + dynamic Planner/Controller agent.

Requires `langchain-anthropic` and `ANTHROPIC_API_KEY`:
    PYTHONPATH=src python examples/countries_introspection_agent.py
"""

from __future__ import annotations

from langchain_anthropic import ChatAnthropic

from langchain_graphql.gql_executor import ExecutorLimits, GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import (
    AgentBudgetConfig,
    create_graphql_planner_agent,
)
from langchain_graphql.schema_engine import SchemaPolicy

# Bootstrap the live Countries GraphQL schema via introspection (read-only)
executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
    policy=SchemaPolicy(allow_mutations=False),
    executor_limits=ExecutorLimits(max_output_bytes=32_768),
)

toolkit = GraphQLToolkit(executor=executor)

llm = ChatAnthropic(model="claude-sonnet-5-6")
agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    budget=AgentBudgetConfig(max_combined_tool_message_bytes=32_768),
)

response = agent.invoke("Give me details on Brazil using the GraphQL tools.")
print(response.answer)
