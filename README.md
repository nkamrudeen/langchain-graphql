# langchain-graphql

**AST-validated, read-only GraphQL schema engine, pinned sync/async HTTP executor, LangChain toolkit, and LangGraph Planner/Controller agent.**

> **Version 1.0 Scope — Read-Only Search & Query Only**
> `langchain-graphql` **v1.0.0** is intentionally scoped strictly to **read-only GraphQL discovery and query/search execution**. All GraphQL **mutation** and **subscription** capabilities are unconditionally disabled across every layer (`schema_engine`, `gql_executor`, `gql_toolkit`, and `planner_controller_agent`). Attempting to set `SchemaPolicy(allow_mutations=True)` raises a `ValidationError`, and any `mutation` document is rejected offline with `MUTATION_DISABLED` and zero outbound HTTP requests. Opt-in approval-gated mutations are deferred to a future release.

---

## Why `langchain-graphql`?

Connecting LLM agents to GraphQL APIs naively fails in two ways: dumping full SDL or introspection JSON exhausts context windows (especially on cyclic schemas), and letting an LLM send raw unvalidated queries directly over HTTP creates security and reliability risks.

`langchain-graphql` solves this with four composable layers mirroring LangChain's OpenAPI toolkit architecture on modern `langchain-core` and `langgraph` primitives:

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **Schema Engine** | `langchain_graphql.schema_engine` | Offline immutable `SchemaCatalog` (SDL / SDL file / introspection JSON), cycle-free depth-1 progressive navigation, and 10-stage AST/policy `QueryValidator` issuing `ValidatedDocument` tokens. |
| **GraphQL Executor** | `langchain_graphql.gql_executor` | Pinned sync/async `httpx` transport (`GraphQLExecutor`), isolated caller-only live introspection (with 2018-spec fallback) and atomic catalog refresh, credential redaction, dual raw/decompressed streaming wire caps, and iterative JSON pruning. |
| **GraphQL Toolkit** | `langchain_graphql.gql_toolkit` | `GraphQLToolkit(BaseToolkit)` exposing read-only `BaseTool`s (`list_operations`, `inspect_type`, `execute_query`, optional dry-run `validate_query`), plus `GraphQLOperation` → typed `StructuredTool` builders (`operation_tool`, `document_tool`) for direct `llm.bind_tools([...])`. |
| **Planner/Controller Agent** | `langchain_graphql.planner_controller_agent` | Optional (`[langgraph]` extra) two-role LangGraph `Planner` + `Controller` workflow (`create_graphql_planner_agent`) with untrusted-data isolation, state compaction, read-only memoization, and non-bypassable step/tool/token/deadline budgets. |

---

## Installation

Requires **Python 3.11+**.

```bash
# Core package (schema_engine + gql_executor + gql_toolkit)
pip install langchain-graphql

# With optional LangGraph Planner + Controller agent
pip install "langchain-graphql[langgraph]"

# Plus your preferred LangChain chat model provider, e.g.:
pip install langchain-openai
# or
pip install langchain-anthropic
```

---

## Quickstart

### 1. Live Introspection + Planner/Controller Agent

```python
from langchain_openai import ChatOpenAI

from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.planner_controller_agent import create_graphql_planner_agent
from langchain_graphql.schema_engine import SchemaPolicy

# Bootstrap a read-only schema snapshot from a live GraphQL endpoint
executor = GraphQLExecutor.from_introspection(
    endpoint="https://countries.trevorblades.com/graphql",
    policy=SchemaPolicy(allow_mutations=False),
)

# Build the read-only LangChain BaseToolkit (zero URL/auth inputs exposed to the LLM)
toolkit = GraphQLToolkit(executor=executor)

# Run the LangGraph Planner + Controller workflow
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_graphql_planner_agent(model=llm, toolkit=toolkit)

response = agent.invoke("Give me details on Brazil, including its capital and currency.")
print(response.status)            # "completed"
print(response.answer)            # Grounded answer synthesized from GraphQL data
print(response.execution_traces)  # Compact metadata traces (fingerprints, latency, errors)
```

### 2. Static SDL File + Query Allowlist/Denylist

```python
from langchain_graphql.gql_executor import GraphQLExecutor
from langchain_graphql.gql_toolkit import GraphQLToolkit
from langchain_graphql.schema_engine import SchemaCatalog, SchemaPolicy

catalog = SchemaCatalog.from_sdl_file(
    "examples/petstore.graphql",
    policy=SchemaPolicy(
        query_denylist=frozenset({"secretAdminAudit"}),
    ),
)

executor = GraphQLExecutor(
    endpoint="https://api.petstore.example/graphql",
    catalog=catalog,
    static_headers={"Authorization": "Bearer <your-token>"},
)

toolkit = GraphQLToolkit(executor=executor)
tools = toolkit.get_tools()
# [ListGraphQLOperationsTool, InspectGraphQLTypeTool, ExecuteGraphQLQueryTool]
```

### 3. Deterministic Per-Operation Typed `StructuredTool` (`llm.bind_tools`)

When you want the LLM to fill typed variables without writing GraphQL syntax at all, bind either a single root query field (`toolkit.operation_tool`) or a custom query document (`toolkit.document_tool`):

```python
# Option A: From a single root query field
pet_tool = toolkit.operation_tool(
    "pet",
    selection_set="id name status",
    name="getPetById",
    description="Find pet by ID from the Petstore GraphQL API.",
)

# Option B: From a custom GraphQL query document
pets_by_status_tool = toolkit.document_tool(
    """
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
    """,
    operation_name="GetPetsByStatusWithOwner",
    name="get_pets_by_status",
    description="Fetch pets matching a status along with their owner details.",
)

llm_with_tools = llm.bind_tools([pet_tool, pets_by_status_tool])
```

You can also restrict the Planner/Controller agent to specific custom query tools via `create_graphql_planner_agent(model=llm, toolkit=toolkit, tools=[pets_by_status_tool])`.

---

## Security & Reliability Guarantees

* **Strictly Read-Only in v1.0:** Mutations and subscriptions are unconditionally blocked at both policy and AST validation layers (`MUTATION_DISABLED` / `OPERATION_TYPE_FORBIDDEN`) with zero outbound HTTP calls; mutation types are hidden from schema discovery.
* **Single-Pass Pre-Flight AST Validation:** Pre-parse byte/token/comment bounds, linear fragment-cycle detection, bottom-up DAG complexity/depth/alias caps, optional static cost estimation, root-selection fragment closure policy checks, and strict `variables` schema coercion.
* **Pinned Endpoints & Credential Isolation:** HTTPS required by default, redirects disabled (`follow_redirects=False`), ambient environment credentials disabled (`trust_env=False`), zero URL/header parameters on LLM tool schemas, and automatic credential redaction across responses, errors, and audit events.
* **Two-Tier Payload Bounds:** Dual raw/decompressed streaming wire caps via `httpx.stream()` prevent decompression bombs/OOMs, paired with iterative structure-preserving JSON pruning for compact LLM envelopes.
* **Untrusted-Data Isolation & Budgets:** Schema metadata (`description`, `deprecationReason`, `defaultValue`) is omitted by default (`metadata_policy="omit"`), API payloads are wrapped in untrusted delimiters, Planner sees only compact handoff summaries, and non-bypassable step/tool/token/deadline ceilings prevent runaway loops.

---

## Documentation & Examples

* **Documentation Site (GitHub Pages):** <https://nkamrudeen.github.io/langchain-graphql/>
* **Step-by-Step Tutorials:** [docs/tutorials.md](docs/tutorials.md)
* **User Guide:** [docs/langchain_graphql_usage_guide.md](docs/langchain_graphql_usage_guide.md)
* **Publishing & Release Instructions:** [PUBLISHING.md](PUBLISHING.md)
* **Runnable Offline Examples** (no API keys or network required):
  ```bash
  PYTHONPATH=src python examples/petstore_planner_agent.py --offline
  PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline
  PYTHONPATH=src python examples/petstore_structured_tool.py --offline
  PYTHONPATH=src python examples/petstore_react_agent.py --offline
  ```
* **Live Public GraphQL API Examples** (Countries API):
  * `examples/countries_langgraph_agent.py` — Parent LangGraph `StateGraph` workflow embedding the GraphQL agent as a node
  * `examples/countries_introspection_agent.py` — Live introspection + dynamic Planner/Controller agent
  * `examples/countries_operation_tool_agent.py` — `toolkit.operation_tool(...)` + Planner/Controller agent
  * `examples/countries_document_tool_agent.py` — `toolkit.document_tool(...)` + Planner/Controller agent
  * `examples/petstore_quickstart.py` — Minimal Petstore SDL quickstart

---

## Development

```bash
# Install with dev and langgraph dependencies
uv sync --all-extras --dev

# Run test suite
pytest -q

# Lint & strict type check
ruff check src tests examples
mypy src
```

---

## License

MIT
