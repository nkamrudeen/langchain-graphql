# Architecture & API Overview

`langchain-graphql` is structured as four layered, acyclic Python modules. Each lower layer has zero dependency on higher layers—in particular, `schema_engine` performs zero network I/O, `gql_executor` has zero `langchain-core` or `langgraph` imports, and `planner_controller_agent` is isolated behind the optional `[langgraph]` extra.

```mermaid
flowchart TD
    schema_engine["schema_engine\n(Offline SchemaCatalog & 10-Stage QueryValidator)"]
    gql_executor["gql_executor\n(Pinned Sync/Async httpx Transport & JSON Pruner)"]
    gql_toolkit["gql_toolkit\n(LangChain BaseToolkit, BaseTools & GraphQLOperation)"]
    planner_agent["planner_controller_agent [langgraph]\n(Two-Role Planner + Controller StateGraph)"]

    schema_engine --> gql_executor
    schema_engine --> gql_toolkit
    gql_executor --> gql_toolkit
    gql_toolkit --> planner_agent
```

---

## 1:1 Mapping from LangChain's OpenAPI Toolkit

| LangChain OpenAPI Pattern | `langchain-graphql` Equivalent | Purpose |
| :--- | :--- | :--- |
| `OpenAPISpec.from_spec_dict(...)` / `.from_url(...)` | `SchemaCatalog.from_sdl(...)`, `SchemaCatalog.from_sdl_file(...)`, `GraphQLExecutor.from_introspection(...)` | Ingests and validates the API schema into an immutable snapshot with a deterministic `schema_fingerprint`. |
| `ReducedOpenAPISpec` + `JsonToolkit` | `catalog.reduced_operation_summary()`, `list_operations`, `inspect_type` | Cycle-free, byte-bounded progressive schema exploration without dumping full SDL into prompts. |
| `APIOperation.from_openapi_spec(...)` + `StructuredTool` | `toolkit.operation_tool(...)`, `toolkit.document_tool(...)`, `GraphQLOperation` | Synthesizes a strict Pydantic `args_schema` and binds a single read-only GraphQL query as a `StructuredTool`. |
| `RequestsToolkit(allow_dangerous_requests=False)` | `GraphQLExecutor` + `SchemaPolicy()` | Pinned HTTPS transport, caller-side auth injection, AST-gated read-only execution. |
| `OpenAPIToolkit` | `GraphQLToolkit(executor=executor)` | Role-scoped `BaseToolkit` exposing `list_operations`, `inspect_type`, `execute_query`, and optional `validate_query`. |
| `create_openapi_agent` | `create_graphql_planner_agent(model=llm, toolkit=toolkit)` | Hierarchical LangGraph Planner + Controller workflow with untrusted-data isolation and execution ceilings. |

---

## Public API Reference by Module

### 1. `langchain_graphql.schema_engine`

* **`SchemaCatalog`**: Immutable snapshot constructed via `from_sdl()`, `from_sdl_file()`, or `from_introspection()`.
  * `reduced_operation_summary(max_bytes=...)` → `OperationSummaryView`
  * `list_operations(operation_type=..., search=..., offset=..., limit=...)` → `OperationListPage`
  * `inspect_type(type_name, field_filter=..., offset=..., limit=...)` → `TypeInspectionView` (depth 1, cycle-free)
* **`SchemaPolicy`**: Configures `query_allowlist`, `query_denylist`, `allow_introspection_fields`, `deprecation_policy`, and `metadata_policy` (`"omit"`, `"sanitize"`, or `"raw"`). Setting `allow_mutations=True` raises a `ValidationError` in v1.0.
* **`QueryValidator`**: Runs the 10-stage offline pipeline (`validate(...)` → `ValidationResult` containing a `ValidatedDocument` token) and O(1) token verification (`verify_document(...)`).
* **Limits & Telemetry**: `SchemaIngestionLimits`, `ValidationLimits`, `CatalogViewLimits`, `AuditEvent`, `AuditHook`, `CanonicalError`, `ErrorCode`, `ErrorCategory`.

### 2. `langchain_graphql.gql_executor`

* **`GraphQLExecutor`**:
  * Bootstrap via `GraphQLExecutor(endpoint, catalog=...)` or live introspection (`from_introspection` / `afrom_introspection`, `introspect` / `aintrospect`).
  * Atomic snapshot swaps via `refresh_catalog()` / `arefresh_catalog()` without tearing down HTTP connection pools.
  * Non-throwing `execute(...)` / `aexecute(...)` returning an additive-only `ExecutionEnvelope`.
* **Configuration Models**: `EndpointConfig`, `TransportConfig`, `ExecutorLimits`, `ExecutionContext`, `AuthHeaderProvider`, `PreDispatchApprovalHook`.

### 3. `langchain_graphql.gql_toolkit`

* **`GraphQLToolkit(BaseToolkit)`**:
  * `get_discovery_tools()` → `[ListGraphQLOperationsTool, InspectGraphQLTypeTool]`
  * `get_planner_tools()` → `[ListGraphQLOperationsTool]`
  * `get_execution_tools()` → `[ExecuteGraphQLQueryTool]`
  * `get_tools()` → discovery + execution tools (+ optional `ValidateGraphQLQueryTool` when `include_validate_tool=True`)
  * `operation_tool(field, selection_set=..., ...)` → typed `StructuredTool`
  * `document_tool(document, operation_name=..., ...)` → typed `StructuredTool`
* **`GraphQLOperation`**: Lower-level extractor (`from_schema`, `from_document`, `to_tool`) mirroring LangChain's `APIOperation`.

### 4. `langchain_graphql.planner_controller_agent` *(optional `[langgraph]` extra)*

* **`create_graphql_planner_agent(model=..., toolkit=..., tools=None, budget=None, checkpointer=None, ...)`** → `CompiledGraphQLAgent`
  * Supports sync `invoke(...)` and async `ainvoke(...)` returning a structured `AgentResponse` (`status`, `answer`, `schema_fingerprint`, `execution_traces`, usage counters).
* **`AgentBudgetConfig`**: Configures `max_steps`, `max_replans`, `max_tool_calls`, `max_tool_calls_per_turn`, `max_combined_tool_message_bytes`, `max_model_calls`, `max_total_tokens`, and `active_deadline_s`.
* **`is_langgraph_available()`**: Safe runtime feature check that never raises `ImportError`.
