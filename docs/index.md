# langchain-graphql

**AST-validated, read-only GraphQL schema engine, pinned HTTP executor, LangChain toolkit, and LangGraph Planner/Controller agent.**

[![PyPI version](https://img.shields.io/pypi/v/langchain-graphql)](https://pypi.org/project/langchain-graphql/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/langchain-graphql)](https://pypi.org/project/langchain-graphql/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/nkamrudeen/langchain-graphql/blob/main/LICENSE)

!!! info "Version 1.0 Scope — Read-Only Search & Query"
    `langchain-graphql` **v1.0.0** is intentionally scoped strictly to **read-only GraphQL schema discovery and query/search execution**. All GraphQL mutations and subscriptions are unconditionally disabled across every layer (`SchemaPolicy(allow_mutations=True)` raises a `ValidationError`, and any `mutation` document fails closed offline with `MUTATION_DISABLED` and zero outbound HTTP requests).

---

## Installation

=== "pip"

    ```bash
    # Core package (schema_engine + gql_executor + gql_toolkit)
    pip install langchain-graphql

    # With optional LangGraph Planner + Controller agent
    pip install "langchain-graphql[langgraph]"
    ```

=== "uv"

    ```bash
    # Core package
    uv add langchain-graphql

    # With optional LangGraph Planner + Controller agent
    uv add "langchain-graphql[langgraph]"
    ```

---

## Quickstart

### 1. Live Introspection + Planner/Controller Agent

```python
from langchain_openai import ChatOpenAI

from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import create_graphql_planner_agent

# Bootstrap a read-only schema snapshot from a live GraphQL endpoint
executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
)

# Expose read-only discovery and AST-gated query tools (zero URL/auth args)
toolkit = GraphQLToolkit(executor=executor)

# Run the two-role LangGraph Planner + Controller workflow
agent = create_graphql_planner_agent(
    model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
    toolkit=toolkit,
)

response = agent.invoke("Give me details on Brazil, including its capital and currency.")
print(response.status)  # "completed"
print(response.answer)  # Grounded final answer
```

### 2. Deterministic Per-Operation Typed `StructuredTool`

When you want the LLM to fill typed variables without writing GraphQL syntax, wrap either a root query field (`operation_tool`) or a custom query document (`document_tool`):

```python
country_tool = toolkit.document_tool(
    """
    query getCountryByCode($code: ID!) {
      country(code: $code) {
        name
        capital
        currency
        languages { code name }
      }
    }
    """,
    operation_name="getCountryByCode",
    name="getCountryByCode",
    description="Find country details by ISO code.",
)

llm_with_tools = llm.bind_tools([country_tool])
```

---

## Core Modules

| Layer | Package | Role |
| :--- | :--- | :--- |
| **Schema Engine** | `langchain_graphql.schema_engine` | Offline immutable `SchemaCatalog`, cycle-free depth-1 navigation, and 10-stage AST/variables `QueryValidator`. |
| **GraphQL Executor** | `langchain_graphql.gql_executor` | Pinned sync/async `httpx` transport, isolated live introspection + atomic refresh, credential redaction, streaming wire caps, and iterative JSON pruning. |
| **GraphQL Toolkit** | `langchain_graphql.gql_toolkit` | `GraphQLToolkit(BaseToolkit)` (`list_operations`, `inspect_type`, `execute_query`, optional `validate_query`) and `GraphQLOperation` → typed `StructuredTool` builders. |
| **Planner/Controller Agent** | `langchain_graphql.planner_controller_agent` | Optional (`[langgraph]` extra) LangGraph workflow with untrusted-data isolation, state compaction, read-only memoization, and non-bypassable execution budgets. |

---

## Next Steps

* **[User Guide](langchain_graphql_usage_guide.md)** — Full walkthrough of static SDL, live introspection, typed `StructuredTool`s, multi-tenant auth, and budgets.
* **[Architecture & API](architecture.md)** — Layer diagram, 1:1 OpenAPI toolkit mapping, and public API overview.
* **[Security Model](security.md)** — Defense-in-depth validation, endpoint pinning, credential isolation, and untrusted-data framing.
* **[Runnable Examples](examples.md)** — Offline mock demos and live public Countries GraphQL API scripts.
