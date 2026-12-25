# Step-by-Step Tutorials

This page walks through **six end-to-end tutorials** covering the most common ways to use `langchain-graphql` **v1.0** (read-only GraphQL discovery and query/search).

!!! info "Prerequisites"
    * Python **3.11+**
    * Core library: `pip install langchain-graphql`
    * LangGraph agent tutorials (1, 5, 6): `pip install "langchain-graphql[langgraph]"`
    * A LangChain chat model provider such as `langchain-openai` (`OPENAI_API_KEY`) or `langchain-anthropic` (`ANTHROPIC_API_KEY`)

---

## Tutorial 1 — Live Introspection Agent (Dynamic Schema Exploration)

**Best for:** Public or internal GraphQL APIs with `__schema` introspection enabled where you want an agent to discover queries and answer open-ended read-only questions.

### Step 1: Bootstrap the schema via live introspection
`GraphQLExecutor.from_introspection()` fetches the schema (with automatic 2018-spec fallback), builds an immutable `SchemaCatalog`, and pins the HTTPS endpoint.

```python
from langchain_graphql import ExecutorLimits, GraphQLExecutor, SchemaPolicy

executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
    policy=SchemaPolicy(allow_mutations=False),
    executor_limits=ExecutorLimits(max_output_bytes=32_768),
)
print("Loaded schema fingerprint:", executor.catalog.schema_fingerprint[:12])
```

### Step 2: Create the read-only `GraphQLToolkit`
The toolkit exposes `list_operations`, `inspect_type`, and `execute_query` with **zero URL or auth parameters** in any tool schema.

```python
from langchain_graphql import GraphQLToolkit

toolkit = GraphQLToolkit(executor=executor)
print("Available tools:", [tool.name for tool in toolkit.get_tools()])
# ['list_operations', 'inspect_type', 'execute_query']
```

### Step 3: Build the Planner + Controller LangGraph agent with budgets
Always set an `AgentBudgetConfig` in production so steps, tool calls, tokens, and wall-clock time are strictly capped.

```python
from langchain_openai import ChatOpenAI
from langchain_graphql import AgentBudgetConfig, create_graphql_planner_agent

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    budget=AgentBudgetConfig(
        max_steps=12,
        max_tool_calls=8,
        max_combined_tool_message_bytes=32_768,
        active_deadline_s=30.0,
    ),
)
```

### Step 4: Invoke and inspect structured results
```python
response = agent.invoke("Give me details on Brazil: capital, currency, and languages.")
print("Status:", response.status)          # "completed"
print("Answer:", response.answer)          # Grounded natural-language answer
for trace in response.execution_traces:
    print(trace.tool_name, trace.ok, trace.latency_ms)
```

**Full runnable file:** [`examples/countries_introspection_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_introspection_agent.py)

---

## Tutorial 2 — Static SDL File + Query Allowlist/Denylist & Auth Headers

**Best for:** Production GraphQL APIs where live introspection is disabled and internal/admin root queries must be hidden from agents.

### Step 1: Save your GraphQL schema as an `.graphql` SDL file
For example, [`examples/petstore.graphql`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore.graphql) defines `pet`, `findPetsByStatus`, and an internal `secretAdminAudit` query.

### Step 2: Load the SDL offline with a strict `SchemaPolicy`
Use `query_allowlist` and/or `query_denylist` (denylist always wins). Leave `metadata_policy="omit"` (default) to strip untrusted SDL descriptions from prompts.

```python
from langchain_graphql import SchemaCatalog, SchemaPolicy

catalog = SchemaCatalog.from_sdl_file(
    "examples/petstore.graphql",
    policy=SchemaPolicy(
        query_allowlist=frozenset({"pet", "findPetsByStatus"}),
        query_denylist=frozenset({"secretAdminAudit"}),
        metadata_policy="omit",
    ),
)
```

### Step 3: Pin the HTTPS endpoint and caller-only auth headers
Headers are injected exclusively inside the transport layer and automatically scrubbed from errors and responses.

```python
import os
from langchain_graphql import GraphQLExecutor, GraphQLToolkit

executor = GraphQLExecutor(
    endpoint="https://api.petstore.example/graphql",
    catalog=catalog,
    static_headers={"Authorization": f"Bearer {os.environ['PETSTORE_API_TOKEN']}"},
)
toolkit = GraphQLToolkit(executor=executor)
```

### Step 4: Verify policy enforcement offline
Any query targeting `secretAdminAudit` or any `mutation { ... }` is blocked offline with zero network traffic:

```python
denied = executor.execute("query { secretAdminAudit }")
print(denied.ok, denied.canonical_errors[0].code)  # False OPERATION_POLICY_DENIED

blocked_mut = executor.execute('mutation { renamePet(petId: "10", name: "Rex") { id } }')
print(blocked_mut.ok, blocked_mut.canonical_errors[0].code)  # False MUTATION_DISABLED
```

**Full runnable file (with `--offline` mock mode):** [`examples/petstore_planner_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_planner_agent.py)

---

## Tutorial 3 — Per-Operation Typed `StructuredTool` (`operation_tool`)

**Best for:** Deterministic tool calling where the LLM **never writes GraphQL syntax**—it only fills typed parameters validated by a synthesized Pydantic `args_schema`.

### Step 1: Bootstrap `executor` and `toolkit`
```python
from langchain_graphql import ExecutorLimits, GraphQLExecutor, GraphQLToolkit

executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
    executor_limits=ExecutorLimits(max_output_bytes=32_768),
)
toolkit = GraphQLToolkit(executor=executor)
```

### Step 2: Generate a typed `StructuredTool` from a root query field
Specify the root field name (`"country"`) and the exact GraphQL `selection_set` you want returned:

```python
country_tool = toolkit.operation_tool(
    "country",
    selection_set="name native capital currency languages { code name }",
    name="getCountryByCode",
    description="Find country details by 2-letter ISO code (e.g. 'BR', 'US').",
)
```

### Step 3: Inspect the synthesized input schema
```python
print(country_tool.get_input_schema().model_json_schema()["properties"])
# {'code': {'description': "GraphQL variable '$code' (ID!).", 'title': 'Code', 'type': 'string'}}
```

### Step 4: Bind directly to an LLM **or** pass into the Planner/Controller agent

=== "Direct `llm.bind_tools([...])`"

    ```python
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    ai_msg = llm.bind_tools([country_tool]).invoke("Look up country code BR.")
    for call in ai_msg.tool_calls:
        print(country_tool.invoke(call["args"]))
    ```

=== "Restricted Planner/Controller Agent"

    ```python
    from langchain_openai import ChatOpenAI
    from langchain_graphql import create_graphql_planner_agent

    agent = create_graphql_planner_agent(
        model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        toolkit=toolkit,
        tools=[country_tool],  # Agent can ONLY call getCountryByCode
    )
    print(agent.invoke("Give the country details for BR.").answer)
    ```

**Full runnable file:** [`examples/countries_operation_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_operation_tool_agent.py)

---

## Tutorial 4 — Custom Nested GraphQL Query Document (`document_tool`)

**Best for:** Multi-level nested selections, custom aliases, fragments, or multiple typed `$variables` that you want to author and version-control directly in GraphQL.

### Step 1: Author a named GraphQL query document
```python
COUNTRY_QUERY = """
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
"""
```

### Step 2: Validate and wrap it with `toolkit.document_tool(...)`
`document_tool()` validates the document offline through `executor.validator` (enforcing depth, alias, policy, and read-only rules) and builds a strict Pydantic `args_schema` from its `$variable` declarations.

```python
country_doc_tool = toolkit.document_tool(
    COUNTRY_QUERY,
    operation_name="getCountryByCode",
    name="getCountryByCode",
    description="Fetch country profile, languages, and state codes by ISO code.",
)
```

### Step 3: Execute directly or bind into an agent
```python
# Direct invocation
raw_json = country_doc_tool.invoke({"code": "BR"})
print(raw_json)

# Or inside create_graphql_planner_agent
agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    tools=[country_doc_tool],
)
print(agent.invoke("List the languages and currency of Brazil.").answer)
```

**Full runnable files:**
* Live Countries API: [`examples/countries_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_document_tool_agent.py)
* Offline Petstore demo: [`examples/petstore_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_document_tool_agent.py)

---

## Tutorial 5 — Embedding `langchain-graphql` Inside a Parent LangGraph Workflow

**Best for:** Multi-step LangGraph applications (triage → GraphQL search → post-processing / report generation) where the GraphQL agent acts as one dedicated node.

### Step 1: Build the GraphQL agent once at startup
```python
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

executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
)
toolkit = GraphQLToolkit(executor=executor)
graphql_agent = create_graphql_planner_agent(
    model=ChatAnthropic(model="claude-sonnet-5-6"),
    toolkit=toolkit,
    budget=AgentBudgetConfig(max_steps=12, max_tool_calls=8, active_deadline_s=30.0),
)
```

### Step 2: Define your parent `StateGraph` state
Keep your parent state schema completely decoupled from `PlannerControllerState`:

```python
class ParentState(TypedDict, total=False):
    question: str
    graphql_answer: str
    graphql_status: str
    final_report: str
```

### Step 3: Wrap `graphql_agent.invoke` (or `ainvoke`) as a node
Always forward `config: RunnableConfig` so `correlation_id`, `tenant_id`, and deadlines propagate into the executor.

```python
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
```

### Step 4: Compile and run the parent workflow
```python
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
```

**Full runnable file:** [`examples/countries_langgraph_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_langgraph_agent.py)

---

## Tutorial 6 — Multi-Tenant Async Service with Audit Logging & Atomic Refresh

**Best for:** Production async web backends (FastAPI, Starlette, LangGraph Server) serving multiple tenants with strict credential isolation, compliance audit logs, and zero-downtime schema reloads.

### Step 1: Resolve tenant credentials inside `auth_header_provider`
Never put raw bearer tokens or API keys inside `RunnableConfig["configurable"]` (doing so fails closed with `AUTH_PROVIDER_ERROR`). Pass only opaque `tenant_id` / `caller_id` strings and fetch secrets inside `auth_header_provider`.

```python
from langchain_graphql import AuditEvent, ExecutionContext

TENANT_TOKENS = {
    "acme": "tok-acme-live-secret",
    "globex": "tok-globex-live-secret",
}

async def resolve_tenant_headers(ctx: ExecutionContext) -> dict[str, str]:
    token = TENANT_TOKENS.get(ctx.tenant_id or "")
    if not token:
        raise RuntimeError("Unknown tenant")
    return {"Authorization": f"Bearer {token}"}

def log_audit_event(event: AuditEvent) -> None:
    # Guaranteed credential-free (fingerprints, error codes, latency, correlation_id)
    print(
        f"[AUDIT] {event.event_type} corr={event.correlation_id} "
        f"op={event.operation_name} errors={event.error_codes}"
    )
```

### Step 2: Run inside `async with GraphQLExecutor(...)` with a tenant-isolated checkpointer
When combining `tenant_id` with a persistent LangGraph checkpointer, prefix `thread_id` with `<tenant_id>:` to enforce tenant isolation.

```python
import asyncio
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from langchain_graphql import (
    AgentBudgetConfig,
    GraphQLExecutor,
    GraphQLToolkit,
    SchemaCatalog,
    SchemaPolicy,
    create_graphql_planner_agent,
)

async def run_service_request() -> None:
    catalog = SchemaCatalog.from_sdl_file(
        "examples/petstore.graphql",
        policy=SchemaPolicy(query_denylist=frozenset({"secretAdminAudit"})),
    )

    async with GraphQLExecutor(
        endpoint="https://api.petstore.example/graphql",
        catalog=catalog,
        auth_header_provider=resolve_tenant_headers,
        audit_hook=log_audit_event,
        fail_closed_audit=True,
    ) as executor:
        toolkit = GraphQLToolkit(executor=executor)
        agent = create_graphql_planner_agent(
            model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
            toolkit=toolkit,
            budget=AgentBudgetConfig(max_steps=12, max_tool_calls=6, active_deadline_s=20.0),
            checkpointer=MemorySaver(),
            audit_hook=log_audit_event,
        )

        # Pass opaque tenant_id and tenant-prefixed thread_id ("acme:...")
        config = {
            "configurable": {
                "tenant_id": "acme",
                "caller_id": "user-42",
                "correlation_id": "corr-abc-1",
                "thread_id": "acme:session-1",
            }
        }
        response = await agent.ainvoke("List all available pets.", config=config)
        print(response.status, response.answer)

        # Later, refresh schema atomically without closing the HTTP connection pool:
        # await executor.arefresh_catalog(schema_version="v2")

# asyncio.run(run_service_request())
```

---

## Where to Go Next

* Review all defense-in-depth protections in the **[Security Model](security.md)**.
* Explore the module layers and public APIs in **[Architecture & API](architecture.md)**.
* Run the zero-key mock scripts listed in **[Runnable Examples](examples.md)**.
