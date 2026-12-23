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

# countries_tool = toolkit.operation_tool(
#     "country",
#     selection_set="""
#         name
#         native
#         capital
#         emoji
#         currency
#         languages {
#             code
#             name
#         }
#         states {
#             code
#         }
#     """,
#     name="getCountryByCode",
#     description="Find the country by code from Countries GraphQL API.",
# )


countries_tool = toolkit.document_tool(
    """
    query getCountryByCode($code: ID!) {
      country(code: $code) {
        name
        native
        capital
        emoji
        currency
        languages {
          code
          name
        }
        states {
          code
        }
      }
    }
    """,
    operation_name="getCountryByCode",
    name="getCountryByCode",
    description="Find the country by code from Countries GraphQL API.",
)

llm = ChatAnthropic(model="claude-sonnet-5-6")
agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    tools=[countries_tool],
    budget=AgentBudgetConfig(max_combined_tool_message_bytes=32_768),
)

response = agent.invoke("Give the country details for BR.")
print(response.answer)
