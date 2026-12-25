---
hide:
  - navigation
---

<div class="lgql-hero" markdown>

# langchain-graphql

<p class="lgql-hero-tagline">
  AST-validated, read-only GraphQL schema engine, pinned HTTP executor, LangChain toolkit, and LangGraph agent — built for safe, reliable LLM search over GraphQL APIs.
</p>

<div class="lgql-hero-badges" markdown>
[![PyPI version](https://img.shields.io/pypi/v/langchain-graphql?color=0d9488&label=PyPI)](https://pypi.org/project/langchain-graphql/)
[![Python versions](https://img.shields.io/pypi/pyversions/langchain-graphql?color=0891b2)](https://pypi.org/project/langchain-graphql/)
[![MIT License](https://img.shields.io/badge/License-MIT-0d9488.svg)](https://github.com/nkamrudeen/langchain-graphql/blob/main/LICENSE)
[![v1.0 Read-Only](https://img.shields.io/badge/v1.0-Read--Only%20Search%20%26%20Query-0f766e.svg)](security.md)
</div>

=== "pip"

    ```bash
    pip install langchain-graphql
    # With optional LangGraph Planner + Controller agent:
    pip install "langchain-graphql[langgraph]"
    ```

=== "uv"

    ```bash
    uv add langchain-graphql
    # With optional LangGraph Planner + Controller agent:
    uv add "langchain-graphql[langgraph]"
    ```

<div class="lgql-hero-actions" markdown>
[:material-rocket-launch: Start Tutorials](tutorials.md){ .md-button .md-button--primary }
[:material-book-open-variant: User Guide](langchain_graphql_usage_guide.md){ .md-button }
[:material-shield-check: Security Model](security.md){ .md-button }
[:fontawesome-brands-github: GitHub](https://github.com/nkamrudeen/langchain-graphql){ .md-button }
</div>

</div>

!!! tip "Version 1.0 Scope — Read-Only Search & Query Only"
    `langchain-graphql` **v1.0** unconditionally disables GraphQL **mutations** and **subscriptions** across every layer (`SchemaPolicy(allow_mutations=True)` raises a `ValidationError`, and any `mutation` document fails closed offline with `MUTATION_DISABLED` and zero outbound HTTP calls).

---

## Choose Your Integration Pattern

<div class="grid cards" markdown>

-   :material-compass-outline:{ .lg .middle } **Live Introspection Agent**

    ---

    Point at any GraphQL endpoint with `__schema` enabled. Agents discover root queries (`list_operations`) and inspect cyclic types at depth 1 (`inspect_type`) without blowing up prompts.

    [:octicons-arrow-right-24: Tutorial 1 — Live Introspection](tutorials.md#tutorial-1-live-introspection-agent-dynamic-schema-exploration)

-   :material-wrench-outline:{ .lg .middle } **Deterministic Typed `StructuredTool`s**

    ---

    Don't want the LLM writing GraphQL? Synthesize strict Pydantic `args_schema` tools from a root field (`operation_tool`) or a custom nested query (`document_tool`) for `llm.bind_tools([...])`.

    [:octicons-arrow-right-24: Tutorials 3 & 4 — Typed Tools](tutorials.md#tutorial-3-per-operation-typed-structuredtool-operation_tool)

-   :material-file-lock-outline:{ .lg .middle } **Static SDL & Query Allowlists**

    ---

    Load `.graphql` files offline when introspection is turned off in production. Enforce `query_allowlist` / `query_denylist`, pin HTTPS endpoints, and inject caller-only auth headers.

    [:octicons-arrow-right-24: Tutorial 2 — Static SDL & Policies](tutorials.md#tutorial-2-static-sdl-file-query-allowlistdenylist-auth-headers)

-   :material-graph-outline:{ .lg .middle } **Parent LangGraph Workflows & SaaS**

    ---

    Mount `create_graphql_planner_agent` as a node inside a larger `StateGraph`, resolve per-tenant credentials via `auth_header_provider`, and log credential-free `AuditEvent`s.

    [:octicons-arrow-right-24: Tutorials 5 & 6 — Workflows & Multi-Tenant](tutorials.md#tutorial-5-embedding-langchain-graphql-inside-a-parent-langgraph-workflow)

</div>

---

## 60-Second Quickstart

=== "LangGraph Agent"

    ```python
    from langchain_openai import ChatOpenAI
    from langchain_graphql import (
        AgentBudgetConfig,
        GraphQLExecutor,
        GraphQLToolkit,
        create_graphql_planner_agent,
    )

    executor = GraphQLExecutor.from_introspection(
        endpoint="https://countries.trevorblades.com/graphql",
    )
    toolkit = GraphQLToolkit(executor=executor)

    agent = create_graphql_planner_agent(
        model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        toolkit=toolkit,
        budget=AgentBudgetConfig(max_steps=12, max_tool_calls=8, active_deadline_s=30.0),
    )

    response = agent.invoke("Give me the capital, currency, and languages of Brazil.")
    print(response.answer)
    ```

=== "Typed `StructuredTool`"

    ```python
    from langchain_openai import ChatOpenAI
    from langchain_graphql import GraphQLExecutor, GraphQLToolkit

    executor = GraphQLExecutor.from_introspection(
        endpoint="https://countries.trevorblades.com/graphql",
    )
    toolkit = GraphQLToolkit(executor=executor)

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
        description="Fetch country details by 2-letter ISO code.",
    )

    llm_with_tools = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools([country_tool])
    ai_msg = llm_with_tools.invoke("Look up country BR.")
    print(country_tool.invoke(ai_msg.tool_calls[0]["args"]))
    ```

=== "Parent `StateGraph` Node"

    ```python
    from typing import TypedDict
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, StateGraph

    class ParentState(TypedDict, total=False):
        question: str
        graphql_answer: str

    def graphql_lookup(state: ParentState, config: RunnableConfig) -> ParentState:
        resp = graphql_agent.invoke(state["question"], config=config)
        return {"graphql_answer": resp.answer}

    workflow = StateGraph(ParentState)
    workflow.add_node("graphql_lookup", graphql_lookup)
    workflow.add_edge(START, "graphql_lookup")
    workflow.add_edge("graphql_lookup", END)
    app = workflow.compile()
    ```

---

## Defense-in-Depth Built In

<div class="grid cards" markdown>

-   :material-shield-lock-outline:{ .lg .middle } **10-Stage Offline AST Validation**

    ---

    Pre-parse byte/token/comment bounds, linear fragment-cycle detection, saturating fragment-DAG complexity/depth/alias caps, root-selection policy closure, and strict variable coercion before any HTTP call.

-   :material-key-remove:{ .lg .middle } **Pinned Endpoints & Zero Credential Leaks**

    ---

    HTTPS enforced by default, redirects and `trust_env` disabled, zero URL/auth arguments in tool schemas, and automatic `[REDACTED]` scrubbing across data, errors, exceptions, and audit events.

-   :material-speedometer:{ .lg .middle } **Streaming Wire Caps & JSON Pruning**

    ---

    Dual raw/decompressed byte caps via `httpx.stream()` prevent OOMs and decompression bombs, paired with iterative structure-preserving JSON pruning prioritizing GraphQL errors over oversized data.

-   :material-account-lock-outline:{ .lg .middle } **Untrusted-Data Isolation & Budgets**

    ---

    Schema metadata omitted by default (`metadata_policy="omit"`), escaped untrusted-data delimiters, compact Controller-to-Planner handoffs, and non-bypassable step/tool/token/deadline budgets.

</div>

---

## Modular Architecture

| Layer | Import Path | Role |
| :--- | :--- | :--- |
| **Schema Engine** | `langchain_graphql.schema_engine` | Offline immutable `SchemaCatalog`, depth-1 navigation, and 10-stage `QueryValidator` (zero network I/O). |
| **GraphQL Executor** | `langchain_graphql.gql_executor` | Pinned sync/async `httpx` transport, live introspection + atomic refresh, redaction, and JSON pruning (zero LangChain imports). |
| **GraphQL Toolkit** | `langchain_graphql.gql_toolkit` | `GraphQLToolkit(BaseToolkit)` (`list_operations`, `inspect_type`, `execute_query`, optional `validate_query`) + `GraphQLOperation` builders. |
| **Planner/Controller Agent** | `langchain_graphql.planner_controller_agent` | Optional `[langgraph]` two-role workflow with untrusted-data isolation, state compaction, and hard execution ceilings. |

[:octicons-arrow-right-24: Explore full Architecture & API](architecture.md) · [:octicons-arrow-right-24: Browse Runnable Examples](examples.md)
