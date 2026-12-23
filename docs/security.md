# Security Model

`langchain-graphql` is designed with defense-in-depth boundaries so untrusted LLM outputs, untrusted schema metadata, and untrusted upstream API payloads cannot compromise host workers or upstream GraphQL services.

---

## 1. Strictly Read-Only in Version 1.0

* **Policy Gate:** `SchemaPolicy(allow_mutations=True)` raises a Pydantic `ValidationError` in v1.0.
* **Discovery Isolation:** Mutation root types and fields are hidden from `reduced_operation_summary()`, `list_operations()`, and `inspect_type()`.
* **AST & Transport Enforcement:** Any `mutation` document (direct, aliased, fragment-spread, or smuggled alongside a query in a multi-operation document) is rejected offline with `ErrorCode.MUTATION_DISABLED` (`category="terminal"`) and **zero outbound HTTP calls**.
* **Subscriptions:** `subscription` operations and subscription root fragments are unconditionally rejected with `ErrorCode.OPERATION_TYPE_FORBIDDEN`.

---

## 2. Single-Pass 10-Stage Offline Validation

Every GraphQL query and `variables` mapping passes through `QueryValidator` before any HTTP request is dispatched:

1. **Pre-parse bounds:** Rejects oversized query strings (`max_query_bytes`) and validates `variables` structural limits iteratively (`max_variables_bytes`, `max_variables_depth`, `max_variables_collection_len`).
2. **Bounded lexical parse:** Enforces lexer `max_query_tokens` and `max_query_comments`.
3. **Fragment integrity:** Rejects duplicate fragment names and unknown fragment spreads in linear time.
4. **Fragment cycle detection:** Iterative 3-color DFS rejects cyclic fragment spreads (`QUERY_FRAGMENT_CYCLE`).
5. **Fragment-DAG complexity DP:** Bottom-up saturating DP enforces post-expansion `max_depth`, `max_expanded_selections`, and `max_aliases` without exponential blowup on diamond fragments.
6. **Pure-AST operation gating:** Disambiguates `operation_name`, blocks mutations/subscriptions, and blocks `__schema`/`__type` AST-wide unless explicitly opted in.
7. **Optional static query cost:** Invokes caller-supplied `cost_estimator` with deeply frozen read-only variables against `max_query_cost`.
8. **Bounded schema validation:** Rejects hidden root type conditions and runs `graphql-core` `validate(max_errors=...)` with `"Did you mean ..."` schema-disclosure hints stripped.
9. **Root-selection closure policy:** Enforces `query_denylist`-over-`query_allowlist` across root fields, aliases, named fragments, and inline fragments (including interface/union concrete resolution).
10. **Strict variables coercion:** Rejects undeclared variable keys (`VARIABLES_UNDECLARED_KEY`), coerces values against the schema with redacted errors (never echoing raw variable values), and deeply freezes `coerced_variables` inside an immutable `ValidatedDocument`.

---

## 3. Endpoint Pinning & Credential Isolation

* **Pinned HTTPS URL:** `EndpointConfig` requires `https://` by default (`allow_insecure_http=False`), rejects embedded URL userinfo/query parameters/fragments, disables HTTP redirects (`follow_redirects=False`), and disables ambient `.netrc`/proxy environment variables (`trust_env=False`).
* **Zero URL/Auth Tool Inputs:** No `BaseTool` or `StructuredTool` Pydantic schema accepts URLs, headers, tokens, or credentials.
* **Opaque Per-Invocation Context:** `RunnableConfig["configurable"]` rejects raw secret keys (`authorization`, `token`, `api_key`, `cookie`, etc.) fail-closed with `AUTH_PROVIDER_ERROR`. Pass opaque `tenant_id` / `caller_id` identifiers and resolve credentials inside `auth_header_provider`.
* **Automatic Redaction:** Sensitive header values and dynamic provider tokens (plus inline `Bearer`, `Basic`, `Token`, `ApiKey`, and `Digest` credentials) are redacted (`[REDACTED]`) across response data, GraphQL errors, exceptions, and audit events. Prefer `auth_header_provider` over a custom `httpx_auth` handler when response-body redaction of custom non-standard token formats is required.

---

## 4. Two-Tier Payload Bounds & OOM Protection

* **Streaming Wire Caps:** `GraphQLExecutor` reads responses via `httpx.stream()` `iter_raw()` / `aiter_raw()` with `Accept-Encoding: identity` by default (plus chunk-bounded incremental decompression for `gzip`/`deflate`), aborting immediately on raw or decoded `max_wire_bytes` / `max_introspection_bytes` breaches without full-body buffering.
* **Iterative JSON Pruning:** Valid responses exceeding `max_output_bytes` are pruned iteratively (preventing `RecursionError`) while preserving valid JSON structure and prioritizing `graphql_errors` over `data`.

---

## 5. Untrusted-Data Framing & Agent Budgets

* **Schema Metadata Hygiene:** `SchemaPolicy.metadata_policy` defaults to `"omit"`, stripping untrusted schema `description`, `deprecationReason`, and `defaultValue` strings from agent prompts (or use `"sanitize"` to strip control characters and bound length).
* **Planner / Controller State Isolation:** Raw GraphQL payloads are wrapped in `<<<UNTRUSTED_GRAPHQL_DATA>>>` delimiters for the Controller and stored in `result_store`; the Planner receives only compact `HandoffSummary` objects with opaque reference IDs dereferenced strictly at terminal zero-tool synthesis.
* **Non-Bypassable Ceilings:** `AgentBudgetConfig` clamps `RunnableConfig["recursion_limit"]`, enforces step/replan/tool/fan-out/model/token/wall-clock deadlines, memoizes identical read-only calls, short-circuits duplicate failing calls, and terminates cleanly with `status="budget_exhausted"` instead of leaking unhandled `GraphRecursionError`.
* **Multi-Tenant Checkpointer Isolation:** When using a persistent LangGraph checkpointer with `tenant_id`, `thread_id` must be prefixed with `<tenant_id>:` to prevent cross-tenant checkpoint access.
