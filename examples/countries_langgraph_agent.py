from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from langchain_graphql import (
    AgentBudgetConfig,
    GraphQLExecutor,
    GraphQLToolkit,
    create_graphql_planner_agent,
)

# 1. Build the GraphQL Planner/Controller agent once
executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
)
toolkit = GraphQLToolkit(executor=executor)
llm = ChatAnthropic(model="claude-sonnet-5-6")
graphql_agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    budget=AgentBudgetConfig(max_steps=12, max_tool_calls=8, active_deadline_s=30.0),
)


# 2. Define your parent LangGraph workflow state
class ParentState(TypedDict, total=False):
    question: str
    graphql_answer: str
    graphql_status: str
    final_report: str


# 3. Wrap graphql_agent as a node (forward RunnableConfig for tenant_id / correlation_id)
def fetch_from_graphql(state: ParentState, config: RunnableConfig) -> ParentState:
    resp = graphql_agent.invoke(state["question"], config=config)
    return {
        "graphql_answer": resp.answer,
        "graphql_status": resp.status,
    }


def format_report(state: ParentState) -> ParentState:
    return {
        "final_report": f"[{state['graphql_status']}] {state['graphql_answer']}",
    }


# 4. Wire into your parent StateGraph
workflow = StateGraph(ParentState)
workflow.add_node("graphql_lookup", fetch_from_graphql)
workflow.add_node("format_report", format_report)

workflow.add_edge(START, "graphql_lookup")
workflow.add_edge("graphql_lookup", "format_report")
workflow.add_edge("format_report", END)

app = workflow.compile()
result = app.invoke(
    {"question": "What are the capital and currency of Brazil?"},
    config={"configurable": {"correlation_id": "req-123"}},
)
print(result["final_report"])