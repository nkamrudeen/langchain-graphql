# LangChain GraphQL Integration — User Guide & Runnable Examples (v1.0)

This user guide explains how to integrate read-only GraphQL search and query APIs into **LangChain Python** (`langchain-core`) and **LangGraph** agents using `langchain-graphql` **v1.0**, mirroring LangChain's OpenAPI toolkit patterns.

> **Version 1.0 Release Scope (Read-Only Search & Query)**
> In **v1.0.0**, `langchain-graphql` provides **read-only GraphQL schema discovery and query/search capabilities only**. All GraphQL **mutation** and **subscription** capabilities are unconditionally disabled across every layer (`schema_engine`, `gql_executor`, `gql_toolkit`, and `planner_controller_agent`). Opt-in approval-gated mutations are planned for a future release.

> **Implemented & Verified Modules (v1.0)**
> 1. `langchain_graphql.schema_engine` — Offline immutable `SchemaCatalog`, cycle-free progressive navigation, and 10-stage AST/policy `QueryValidator` (queries only; mutations/subscriptions unconditionally blocked).
> 2. `langchain_graphql.gql_executor` — Pinned sync/async `httpx` transport (`GraphQLExecutor`), live introspection with 2018-spec fallback, credential redaction, dual raw/decompressed stream caps, and iterative JSON pruning.
> 3. `langchain_graphql.gql_toolkit` — `GraphQLToolkit(BaseToolkit)`, read-only `BaseTool` suite (`list_operations`, `inspect_type`, `execute_query`, optional dry-run `validate_query`), and `GraphQLOperation` → typed `StructuredTool` extractor.
> 4. `langchain_graphql.planner_controller_agent` — Two-role LangGraph `Planner` + `Controller` read-only search workflow (`create_graphql_planner_agent`), isolated behind the optional `[langgraph]` extra.

---

## 1. Installation

```bash
# Core package (schema_engine + gql_executor + gql_toolkit)
pip install langchain-graphql

# Optional: LangGraph Planner + Controller agent extra
pip install "langchain-graphql[langgraph]"

# Optional: Chat model provider for live LLM runs (e.g. OpenAI or Anthropic)
pip install langchain-openai
```

For local editable development from this repository:
```bash
pip install -e ".[langgraph]"
```

---

## 2. 1:1 Mapping: LangChain OpenAPI Pattern → `langchain-graphql` (v1.0)

| LangChain OpenAPI Concept | `langchain-graphql` Equivalent | Role |
| :--- | :--- | :--- |
| `OpenAPISpec.from_spec_dict(...)` / `.from_url(...)` | `SchemaCatalog.from_sdl_file(...)`, `SchemaCatalog.from_sdl(...)`, `GraphQLExecutor.from_introspection(...)` | Loads and validates the schema into an immutable snapshot (`schema_fingerprint`). |
| `ReducedOpenAPISpec` + `JsonToolkit` | `catalog.reduced_operation_summary()`, `list_operations`, `inspect_type` | Cycle-free, byte-bounded progressive schema discovery without dumping full SDL into prompts. |
| `APIOperation.from_openapi_spec(...)` + `StructuredTool` | `toolkit.operation_tool(...)`, `toolkit.document_tool(...)`, `GraphQLOperation.from_schema(...)` / `from_document(...)` | Synthesizes a typed Pydantic `args_schema` and wraps a read-only GraphQL query as a `StructuredTool` for `llm.bind_tools([...])`. |
| `RequestsToolkit(allow_dangerous_requests=False)` | `GraphQLExecutor` + `SchemaPolicy()` | Pinned HTTPS endpoint, caller-only auth headers, AST-gated read-only query execution. |
| `OpenAPIToolkit` | `GraphQLToolkit(executor=executor)` | Exposes `list_operations`, `inspect_type`, `execute_query` (and optional dry-run `validate_query`) with sync `_run` + async `_arun` parity. |
| `create_openapi_agent` (`Planner` + `Controller`) | `create_graphql_planner_agent(model=llm, toolkit=toolkit)` | Two-role LangGraph Planner + Controller workflow with untrusted-data isolation, state compaction, and non-bypassable budget ceilings. |

---

## 3. Quickstart: Complete Setup (`SchemaCatalog` → `GraphQLExecutor` → `GraphQLToolkit` → Agent)

**Runnable files:** [`examples/petstore.graphql`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore.graphql), [`examples/petstore_planner_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_planner_agent.py)

```python
from langchain_openai import ChatOpenAI

from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import create_graphql_planner_agent
from langchain_graphql.schema_engine import SchemaCatalog, SchemaPolicy

# 1. Load the GraphQL schema from an SDL file (or use GraphQLExecutor.from_introspection)
catalog = SchemaCatalog.from_sdl_file(
    "examples/petstore.graphql",
    policy=SchemaPolicy(
        query_denylist=frozenset({"secretAdminAudit"}),
    ),
)

# 2. Pin the GraphQL HTTPS endpoint and inject caller-side auth headers
executor = GraphQLExecutor(
    endpoint="https://api.petstore.example/graphql",
    catalog=catalog,
    static_headers={"Authorization": "Bearer <your-token>"},
)

# 3. Build the read-only LangChain BaseToolkit (zero URL/auth parameters exposed to the LLM)
toolkit = GraphQLToolkit(executor=executor)

# 4. Run the hierarchical LangGraph Planner + Controller workflow
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_graphql_planner_agent(model=llm, toolkit=toolkit)

response = agent.invoke("Find all available pets and list their names.")
print(response.status)            # "completed"
print(response.answer)            # Grounded final answer
print(response.execution_traces)  # Compact trace metadata (fingerprints, latency, errors)
```

Run offline right now (no API key or network required):
```bash
PYTHONPATH=src python examples/petstore_planner_agent.py --offline
```

---

## 4. Pattern 1 — Per-Operation Typed `StructuredTool` + `llm.bind_tools(...)`

Use this pattern when you want deterministic read-only GraphQL queries where the LLM **never writes GraphQL syntax**—it only fills typed variables validated against a synthesized Pydantic `args_schema`.

### 4.1 From a Single Root Query Field (`toolkit.operation_tool`)
```python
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
```

### 4.2 From a Custom User-Authored GraphQL Query Document (`toolkit.document_tool`)
When your query spans nested relations or custom aliases, pass your own GraphQL query document directly. `toolkit.document_tool(...)` validates the document offline against the schema and synthesizes the Pydantic `args_schema` automatically from its `$variable` definitions.

**Runnable file:** [`examples/petstore_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_document_tool_agent.py)

```python
USER_QUERY_DOCUMENT = """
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

pets_by_status_tool = toolkit.document_tool(
    USER_QUERY_DOCUMENT,
    operation_name="GetPetsByStatusWithOwner",
    name="get_pets_by_status",
    description="Fetch pets matching a status along with their owner details.",
)

llm_with_tools = llm.bind_tools([pets_by_status_tool])
ai_msg = llm_with_tools.invoke("List all available pets and their owners.")
```

You can also restrict the Planner + Controller agent exclusively to one or more typed query tools:
```python
agent = create_graphql_planner_agent(
    model=llm,
    toolkit=toolkit,
    tools=[pets_by_status_tool],
)
```

Run offline right now:
```bash
PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline
```

---

## 5. Pattern 2 — Live Introspection Bootstrap & Atomic Catalog Refresh

When your GraphQL server exposes `__schema` introspection (including older 2018-spec servers), bootstrap directly via `GraphQLExecutor.from_introspection` (or async `afrom_introspection`):

```python
from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.schema_engine import SchemaPolicy

executor = GraphQLExecutor.from_introspection(
    "https://api.petstore.example/graphql",
    policy=SchemaPolicy(),
    static_headers={"Authorization": "Bearer <your-token>"},
)

# Later, refresh the schema snapshot atomically without closing the HTTP pool:
executor.refresh_catalog(schema_version="v2")
```

---

## 6. Version 1.0 Read-Only Policy & Query Scoping

In **v1.0.0**, GraphQL mutations are disabled across every layer:
* `SchemaPolicy(allow_mutations=True)` raises a Pydantic `ValidationError`.
* Schema discovery (`reduced_operation_summary()`, `list_operations()`, `inspect_type("Mutation")`) hides all mutation root types and operations.
* `QueryValidator.validate(...)`, `GraphQLExecutor.execute(...)` / `aexecute(...)`, and `ExecuteGraphQLQueryTool` reject any `mutation` document offline with `ErrorCode.MUTATION_DISABLED` (`category="terminal"`) and **zero outbound HTTP requests**.
* `GraphQLOperation.from_schema(...)` / `from_document(...)` and `toolkit.operation_tool(...)` / `document_tool(...)` reject mutation operations with `ValueError`.
* `GraphQLToolkit.get_tools()` exposes only read-only discovery and query tools (`list_operations`, `inspect_type`, `execute_query`, plus optional dry-run `validate_query`).

To scope which read-only `Query` root fields an agent can discover and execute, use `query_allowlist` and `query_denylist` (denylist always overrides allowlist):

```python
from langchain_graphql.schema_engine import SchemaCatalog, SchemaPolicy

catalog = SchemaCatalog.from_sdl_file(
    "examples/petstore.graphql",
    policy=SchemaPolicy(
        query_allowlist=frozenset({"pet", "findPetsByStatus"}),
        query_denylist=frozenset({"secretAdminAudit"}),
    ),
)
```

---

## 7. Multi-Tenant Per-Invocation Auth & Budgets

Never pass raw bearer tokens or API keys in `RunnableConfig["configurable"]` (doing so fails closed with `AUTH_PROVIDER_ERROR`). Instead, pass opaque `tenant_id` / `caller_id` identifiers and resolve credentials inside `auth_header_provider`:

```python
from langchain_graphql.gql_executor import ExecutionContext, GraphQLExecutor
from langchain_graphql.planner_controller_agent import AgentBudgetConfig

def resolve_tenant_headers(ctx: ExecutionContext) -> dict[str, str]:
    token = fetch_token_from_vault(ctx.tenant_id)
    return {"Authorization": f"Bearer {token}"}

executor = GraphQLExecutor(
    endpoint="https://api.petstore.example/graphql",
    catalog=catalog,
    auth_header_provider=resolve_tenant_headers,
)

budget = AgentBudgetConfig(
    max_steps=12,
    max_tool_calls=8,
    max_tool_calls_per_turn=3,
    active_deadline_s=30.0,
)
```

When using a persistent LangGraph checkpointer with `tenant_id`, always namespace `thread_id` with `<tenant_id>:` (for example, `{"configurable": {"tenant_id": "acme", "thread_id": "acme:session-1"}}`).

---

## 8. Runnable Examples Index

| Example File | Demonstrates | Command |
| :--- | :--- | :--- |
| [`examples/petstore_planner_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_planner_agent.py) | `SchemaCatalog.from_sdl_file` + `GraphQLExecutor` + `GraphQLToolkit` + `operation_tool` + `create_graphql_planner_agent` | `PYTHONPATH=src python examples/petstore_planner_agent.py --offline` |
| [`examples/petstore_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_document_tool_agent.py) | Custom user-authored GraphQL query document bound via `toolkit.document_tool(...)` + `create_graphql_planner_agent` | `PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline` |
| [`examples/petstore_structured_tool.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_structured_tool.py) | Low-level `schema_engine` + manual `StructuredTool` wiring | `PYTHONPATH=src python examples/petstore_structured_tool.py --offline` |
| [`examples/petstore_react_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_react_agent.py) | Low-level `schema_engine` discovery tools + LangGraph `create_react_agent` | `PYTHONPATH=src python examples/petstore_react_agent.py --offline` |
| [`examples/petstore_quickstart.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_quickstart.py) | Minimal Petstore SDL quickstart (`operation_tool` + Planner/Controller agent) | `PYTHONPATH=src python examples/petstore_quickstart.py` *(live)* |
| [`examples/countries_langgraph_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_langgraph_agent.py) | Parent LangGraph `StateGraph` workflow embedding `create_graphql_planner_agent` as a node | `python examples/countries_langgraph_agent.py` *(live)* |
| [`examples/countries_introspection_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_introspection_agent.py) | Live Countries API introspection + dynamic Planner/Controller agent | `PYTHONPATH=src python examples/countries_introspection_agent.py` *(live)* |
| [`examples/countries_operation_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_operation_tool_agent.py) | Live Countries API + `toolkit.operation_tool(...)` + Planner/Controller agent | `PYTHONPATH=src python examples/countries_operation_tool_agent.py` *(live)* |
| [`examples/countries_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_document_tool_agent.py) | Live Countries API + `toolkit.document_tool(...)` + Planner/Controller agent | `PYTHONPATH=src python examples/countries_document_tool_agent.py` *(live)* |

---

## 9. Production Security Checklist

1. **Read-only guarantee (v1.0):** Mutations and subscriptions are unconditionally disabled across all layers; no write operations can be discovered or dispatched.
2. **Scope root queries:** Use `query_allowlist` and `query_denylist` in `SchemaPolicy` to hide internal/admin query fields from both discovery and AST validation.
3. **Keep metadata sanitization enabled:** Leave `metadata_policy="omit"` (default) or `"sanitize"` to prevent prompt injections inside GraphQL `description` / `defaultValue` strings.
4. **Pin HTTPS endpoints & isolate credentials:** Keep `allow_insecure_http=False` and `trust_env=False` (defaults) in `EndpointConfig`; never accept URLs or headers as LLM tool inputs.
5. **Attach a credential-free `AuditHook`:** Pass `audit_hook=...` (with `fail_closed_audit=True` for strict compliance) to record correlation IDs, fingerprints, HTTP status, and error codes without logging raw variables or secrets.
