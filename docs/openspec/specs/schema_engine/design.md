---
sdd_cut_archetype: module
sdd_spec_id: SPEC-schema_engine
sdd_level: COMPONENT
sdd_implements: schema_engine
sdd_impl_status: VERIFIED
---

# Component Design: `schema_engine`

> **Version 1.0 Scope Note:** In `langchain-graphql` **v1.0.0**, GraphQL mutations are unconditionally disabled to ship a read-only search/query release. `SchemaPolicy(allow_mutations=True)` raises a `ValidationError`, navigation hides all mutation root types/fields, and `QueryValidator` unconditionally rejects any `mutation` operation or mutation root fragment with `ErrorCode.MUTATION_DISABLED`. Mutation allowlist/denylist design details below are retained for a future write-capable release.

## 1. Problem Statement & Goals

### 1.1 Overview
`schema_engine` is the foundational offline Python module (`langchain_graphql.schema_engine`) for the LangChain GraphQL Toolkit & Reference Framework. It performs zero network I/O and provides three core surfaces consumed by `gql_executor`, `gql_toolkit`, `planner_controller_agent`, and `reference_guide`:
1. **Atomic Schema Ingestion & Progressive Navigation (`SchemaCatalog`):** Ingests GraphQL schemas from static SDL strings/files or introspection JSON payloads into an immutable snapshot identified by a deterministic `schema_fingerprint`, and exposes byte-bounded operation summaries, paginated root-operation discovery, and cycle-free depth-1 type inspection.
2. **Single-Pass Offline AST & `variables` Validation (`QueryValidator` -> `ValidatedDocument`):** Runs bounded-complexity pre-parse guards, linear fragment-DAG checks, pure-AST operation disambiguation and global/per-tool `OperationType` gating, optional static cost estimation, `graphql-core` schema validation, depth-0 root-operation closure policy enforcement, and post-validation `variables` key/coercion checks, emitting an immutable `ValidatedDocument` token with a canonical `normalized_ast` and `query_fingerprint`.
3. **Authoritative Error-Code Taxonomy & Audit Contracts:** Owns the shared string-backed canonical error-code taxonomy (`terminal`, `agent_correctable`, `transport_retryable`) and credential-free structured audit/telemetry event schemas used across all runtime cuts.

### 1.2 Problem Statement
GraphQL APIs expose a single endpoint backed by a strongly typed, potentially large, wide, and cyclic schema graph. Handing raw SDL or introspection JSON directly to an LLM exhausts prompt context and leaks untrusted schema metadata (`description`, `deprecationReason`, `defaultValue`) into the control plane. Conversely, allowing LLM-authored queries or `variables` to pass directly to network execution—or relying solely on naive depth checks or unpatched `graphql-core` defaults—exposes host workers and upstream servers to:
* Offline CPU/memory exhaustion via oversized schemas/queries, deep JSON/`ofType` nesting (`RecursionError`), token/comment floods, diamond fragment-DAG amplification, and shallow alias fan-out.
* Policy bypasses via `__schema`/`__type` meta-fields, ambiguous multi-operation documents, root-depth interface/union fragment spreads, undeclared `variables` keys silently dropped by `graphql-core`, or mutations routed through a read-only query tool when `allow_mutations=True`.
* Policy drift and duplicate validation CPU overhead when catalog visibility and execution authorization are evaluated independently across layers.

`schema_engine` eliminates these hazards in a single offline, deterministic boundary so downstream transport, toolkit, and agent cuts share one immutable catalog snapshot, one validation pass, and one error taxonomy.

### 1.3 Measurable Goals
* **G-1 — Bounded Offline Schema Ingestion & Immutable Snapshots:** Ingest SDL strings/files and introspection JSON into an atomic immutable `SchemaCatalog` snapshot with deterministic `schema_fingerprint` and pre-materialization iterative bounds (Section 2.2, Section 2.3).
* **G-2 — Cycle-Free Depth-1 Navigation & Default Metadata Sanitization:** Provide byte-bounded operation summaries, paginated root-operation discovery, and policy-consistent depth-1 `inspect_type` views with default-on metadata omission/sanitization (Section 2.2, Section 2.3).
* **G-3 — Linear Pre-Validation Complexity Guards & Compatibility Shim:** Isolate `graphql-core` `3.2.x`/`3.3.x` behind an internal shim and reject oversized documents, token/comment floods, fragment errors/cycles, diamond-DAG blowups, and optional static cost breaches before schema validation (Section 2.2, Section 2.7).
* **G-4 — Pure-AST Policy Gating, Root Closure & `ValidatedDocument` Token:** Enforce `operation_name` disambiguation, unconditional `subscription` and default introspection bans, per-call `allowed_operation_types`, and depth-0 root-selection fragment closure across every operation, emitting an immutable `ValidatedDocument` token (Section 2.2, Section 2.3).
* **G-5 — Two-Stage Ordered `variables` Validation:** Enforce iterative structural/byte `variables` bounds pre-parse and reject undeclared variable keys before `get_variable_values` schema coercion post-validation, freezing `coerced_variables` recursively (Section 2.2, Section 2.3).
* **G-6 — Authoritative Error Taxonomy & Isolated Audit Hooks:** Export the string-backed `CanonicalError` taxonomy, `SchemaEngineError`, additive view/error/audit models, and optional credential-free `AuditHook` with fail-open default and explicit `fail_closed_audit` containment (Section 2.4, Section 2.5).
* **G-7 — Pure Offline Determinism & Packaging Baseline:** Execute zero network I/O with deterministic fingerprints and pure-Python PEP 561 packaging per Section 2.7, verified 100% by offline unit tests and static linters (Section 4.3.1).

---

## 2. Architecture, Interface Schemas & System Invariants

### 2.1 High-Level Architecture
`schema_engine` resides under `src/langchain_graphql/schema_engine/` (packaging baseline in Section 2.7) and executes strictly offline with zero network, `httpx`, `langchain-core`, or `langgraph` imports. Internal `graphql-core` `3.2.x`/`3.3.x` API differences, `GraphQLSchema`, and `DocumentNode` objects remain encapsulated behind read-only `schema_engine` interfaces so callers never mutate underlying AST or schema structures.

```mermaid
flowchart TD
    sdl_in["SDL Text / File / Introspection JSON"] --> ingest["Bounded Ingestion & Normalization (Iterative Caps)"]
    ingest --> shim["graphql-core 3.2/3.3 Compatibility Shim"]
    shim --> catalog["Immutable SchemaCatalog Snapshot (schema_fingerprint, policy_fingerprint)"]
    catalog --> nav["Depth-1 Progressive Navigator (summary, list_operations, inspect_type)"]
    catalog --> val["Single-Pass QueryValidator (10-Stage Offline Pipeline)"]
    doc_in["Candidate Query + Variables + operation_name + allowed_operation_types"] --> val
    val --> token["ValidatedDocument Token (normalized_ast, query_fingerprint, coerced_variables)"]
    val --> errors["Authoritative CanonicalError Taxonomy"]
    ingest --> errors
    val --> audit["Optional Credential-Free AuditHook"]
    ingest --> audit
```

#### Trust Boundary Matrix
| Trust Tier | Inputs & Surfaces | Boundary Guarantee |
| :--- | :--- | :--- |
| **Trusted Host Inputs** | `from_sdl_file` `path` (host bootstrap only), `SchemaPolicy`, `SchemaIngestionLimits`, `ValidationLimits`, `CatalogViewLimits`, `cost_estimator`, `audit_hook`, `fail_closed_audit`, `allowed_operation_types`, `schema_version` | Fail-closed config validation (`extra="forbid"` on policy/limits), non-escalating `allowed_operation_types`, and sanitized error/audit containment for callbacks and host paths. |
| **Untrusted External / LLM Inputs** | `sdl` string, `introspection` payload (`str` / `bytes` / `Mapping`), `query` string, `variables`, `operation_name`, `type_name`, `search`, `field_filter`, `offset`, `limit`, `max_bytes` | Pre-materialization iterative bounds, AST/DAG complexity caps, metadata omission/sanitization, and strict redaction of raw `variables` values and OS/exception details. |

### 2.2 Public Interface Schemas & Behavioral Contracts

#### `SchemaCatalog` (Atomic Immutable Snapshot & Navigator)
All schema-loading entrypoints enforce pre-materialization ingestion limits before constructing an internal immutable `GraphQLSchema` snapshot and fail closed by raising `SchemaEngineError` (wrapping a `terminal` `CanonicalError`) on any limit breach, malformed input, or invalid schema. Static SDL snapshots carry optional caller-supplied `schema_version` and `source_kind=SourceKind.SDL` or `SourceKind.SDL_FILE`; live-introspected snapshots carry `source_kind=SourceKind.INTROSPECTION` and timezone-aware UTC `loaded_at_utc` across all constructors so callers replace stale snapshots atomically without mutating an in-use catalog (RSK-015).

| Entrypoint / Method | Signature & Contract | Behavior & Error Contract |
| :--- | :--- | :--- |
| `SchemaCatalog.from_sdl` | `(sdl: str, *, policy: SchemaPolicy \| None = None, ingestion_limits: SchemaIngestionLimits \| None = None, view_limits: CatalogViewLimits \| None = None, schema_version: str \| None = None, audit_hook: AuditHook \| None = None, fail_closed_audit: bool = False, correlation_id: str \| None = None) -> SchemaCatalog` | Checks UTF-8 byte length `<= max_schema_bytes`, parses SDL once via the `3.2.x`/`3.3.x` shim (`max_lexical_tokens`, `max_comments`, optional `max_source_length`, falling back to `max_tokens` only if absent), enforces all AST caps iteratively before `build_ast_schema()` + bounded `validate_schema()` (`max_types`, aggregated `max_fields_per_type` including `extend type`/all member collections, `max_args_per_field`, `max_oftype_depth`), contains `RecursionError` into `SCHEMA_LIMIT_EXCEEDED`, computes `schema_fingerprint` (SHA-256 of `lexicographic_sort_schema()` with branch-stable canonical formatting), and sets `source_kind=SourceKind.SDL` and UTC `loaded_at_utc`. |
| `SchemaCatalog.from_sdl_file` | `(path: str \| Path, *, policy: SchemaPolicy \| None = None, ingestion_limits: SchemaIngestionLimits \| None = None, view_limits: CatalogViewLimits \| None = None, schema_version: str \| None = None, audit_hook: AuditHook \| None = None, fail_closed_audit: bool = False, correlation_id: str \| None = None) -> SchemaCatalog` | Restricted to trusted host bootstrap paths. Reads file with bounded streaming byte check (`<= max_schema_bytes` before materializing text) and delegates to `from_sdl` with `source_kind=SourceKind.SDL_FILE`. Unreadable/missing files or size breaches raise sanitized `SchemaEngineError` (`SCHEMA_INGESTION_ERROR` / `SCHEMA_LIMIT_EXCEEDED`, `terminal`) without leaking raw OS paths or exception text. |
| `SchemaCatalog.from_introspection` | `(payload: Mapping[str, Any] \| str \| bytes, *, policy: SchemaPolicy \| None = None, ingestion_limits: SchemaIngestionLimits \| None = None, view_limits: CatalogViewLimits \| None = None, schema_version: str \| None = None, audit_hook: AuditHook \| None = None, fail_closed_audit: bool = False, correlation_id: str \| None = None) -> SchemaCatalog` | On `str`/`bytes`, checks `<= max_schema_bytes` and runs an iterative pre-`json.loads()` scanner enforcing `max_json_depth` and `max_json_elements` before `json.loads()`. On `Mapping`, runs an iterative heap-stack byte/depth/element accounting traversal with active-path cycle detection prior to materialization. Enforces `max_types`, `max_fields_per_type`, `max_args_per_field`, and `max_oftype_depth` iteratively before `build_client_schema()` + bounded `validate_schema()` (containing `RecursionError` into `SCHEMA_LIMIT_EXCEEDED`), accepts `{"__schema": ...}` or `{"data": {"__schema": ...}}`, tolerantly normalizes omitted/additive spec fields (RSK-014), and sets `source_kind=SourceKind.INTROSPECTION` and UTC `loaded_at_utc`. |
| `catalog.reduced_operation_summary` | `(max_bytes: int \| None = None) -> OperationSummaryView` | Returns sorted root `Query` (and `Mutation` when `policy.allow_mutations` is `True`) signatures matching `policy` root `denylist`-over-`allowlist` rules (`allowlist=None` allows non-denied; `frozenset()` denies all) and `deprecation_policy` (`"include" \| "hide"`). Applies `metadata_policy` uniformly (including argument `defaultValue` inside `OperationSignature.signature`, `deprecation_reason`, and nested compound defaults). Strictly bounds serialized `byte_length <= max_bytes` (default `view_limits.summary_max_bytes`; emits `operations=()` with `truncated=True` if the first entry exceeds `max_bytes`), always reporting exact `total_operations` and `truncated`. Raises `SchemaEngineError(INVALID_NAVIGATION_ARGUMENT)` if `max_bytes < 1`. |
| `catalog.list_operations` | `(*, operation_type: OperationType \| str = "all", search: str \| None = None, offset: int = 0, limit: int \| None = None) -> OperationListPage` | Filterable, paginated root-operation discovery (`operation_type` in `{"query", "mutation", "all"}`, case-insensitive substring `search` over operation/argument names, `limit` clamped to `<= view_limits.max_page_limit`, rendered args capped at `view_limits.max_args_per_field`). Applies `metadata_policy` (including argument `defaultValue` in `signature` and nested compound defaults) and `deprecation_policy` (`"include" \| "hide"`), and truncates cleanly with `has_more=True` before exceeding `view_limits.max_page_bytes`. Returns an empty page when `operation_type="mutation"` and `policy.allow_mutations=False`. Raises `SchemaEngineError(INVALID_NAVIGATION_ARGUMENT)` on `offset < 0`, `limit < 1`, or invalid `operation_type` (RSK-024). |
| `catalog.inspect_type` | `(type_name: str, *, field_filter: str \| None = None, offset: int = 0, limit: int \| None = None) -> TypeInspectionView` | Cycle-free depth-1 inspection keyed by root-type identity: always hides `schema.subscription_type` and `__`-prefixed types (`SCHEMA_TYPE_NOT_FOUND`), hides `schema.mutation_type` when `policy.allow_mutations=False` or zero mutations pass policy, and filters `schema.query_type` / permitted `schema.mutation_type` fields identically to `list_operations`. Paginates per `kind` (`OBJECT`/`INTERFACE` -> `fields`, `INPUT_OBJECT` -> `input_fields`, `ENUM` -> `enum_values`, `UNION` -> `possible_types`, `SCALAR` -> `total_members=0`), caps args at `max_args_per_field`, truncates cleanly with `has_more=True` on `view_limits.max_page_bytes`, and applies `metadata_policy` uniformly (including argument `deprecation_reason` and nested compound `InputObject`/`List` defaults). Raises `SchemaEngineError(INVALID_NAVIGATION_ARGUMENT)` on `offset < 0` or `limit < 1`. |
| Read-only Snapshot Properties | `policy`, `schema_fingerprint`, `policy_fingerprint`, `schema_version`, `source_kind`, `loaded_at_utc` | All snapshot fields are immutable and `GraphQLSchema` remains internal. `schema_fingerprint` is the SHA-256 hex digest of `lexicographic_sort_schema()` via canonical shim formatting; `policy_fingerprint` is the SHA-256 hex digest of canonical JSON (`sort_keys=True`, sorted `frozenset` lists) over policy fields; `source_kind` is `"sdl" \| "sdl_file" \| "introspection"`; `loaded_at_utc` is timezone-aware UTC `datetime`. |

#### `QueryValidator` (Single-Pass Offline Validation Pipeline)
`QueryValidator(catalog: SchemaCatalog, *, limits: ValidationLimits | None = None, cost_estimator: CostEstimator | None = None, audit_hook: AuditHook | None = None, fail_closed_audit: bool = False)` fails closed with `ValueError` at construction if only one of `cost_estimator` or `limits.max_query_cost` is provided. It exposes `validate(query: str, *, variables: Mapping[str, Any] | None = None, operation_name: str | None = None, allowed_operation_types: frozenset[OperationType | str] | Iterable[OperationType | str | graphql.OperationType] | None = None, correlation_id: str | None = None) -> ValidationResult` (RSK-018) and `verify_document(doc: ValidatedDocument, *, allowed_operation_types: frozenset[OperationType | str] | Iterable[OperationType | str | graphql.OperationType] | None = None) -> CanonicalError | None` (`O(1)` verification of internal factory guard, `schema_fingerprint`, `policy_fingerprint`, `limits_fingerprint`, and `allowed_operation_types` for `gql_executor`, returning `VALIDATED_DOCUMENT_MISMATCH` or `OPERATION_TYPE_FORBIDDEN` on mismatch). `validate()` never raises on invalid queries or `variables`; it fails closed into `ValidationResult(valid=False, document=None, errors=(...))`, sets `normalized_ast`/`query_fingerprint` to `None` on Stage 1–5 rejections and populates them on Stage 6–10 rejections and passes, and emits a credential-free audit event on every outcome.

The single-pass pipeline executes strictly in the following order, short-circuiting on the first failing stage:

| Stage | Guard / Check | Complexity & Failure Code |
| :--- | :--- | :--- |
| 1 | **Pre-parse document & iterative `variables` structural guards:** Verify `query` is a non-empty string with UTF-8 length `<= max_query_bytes`. If `variables` is provided, run a single-pass iterative heap-stack traversal checking `Mapping` structure, strict JSON-compatible types (rejecting `NaN`/`±inf`, non-string dict keys, and unsupported objects), active-path cycle detection, nesting depth `<= max_variables_depth`, collection length `<= max_variables_collection_len`, and incremental UTF-8 byte-length estimation `<= max_variables_bytes` without calling `json.dumps()`. | `O(bytes + \|variables\|)`; `QUERY_LIMIT_EXCEEDED`, `VARIABLES_INVALID_STRUCTURE`, `VARIABLES_LIMIT_EXCEEDED` (`agent_correctable`) |
| 2 | **Bounded lexical parse:** Invoke `parse(...)` via the `3.2.x`/`3.3.x` shim using `max_lexical_tokens=limits.max_query_tokens` and `max_comments=limits.max_query_comments` (and `max_source_length` where supported, falling back to `max_tokens` only if absent); contain `RecursionError` as `QUERY_DEPTH_LIMIT_EXCEEDED`. | Linear in tokens; `QUERY_SYNTAX_ERROR`, `QUERY_TOKEN_LIMIT_EXCEEDED`, `QUERY_DEPTH_LIMIT_EXCEEDED` (`agent_correctable`) |
| 3 | **Upfront fragment integrity pass:** Scan `DocumentNode.definitions` once to reject duplicate fragment names and unknown fragment spreads before constructing the fragment graph. | `O(\|V\| + \|E\|)`; `QUERY_FRAGMENT_ERROR` (`agent_correctable`) |
| 4 | **Fragment-cycle detection:** Run an iterative 3-color DFS over the fragment spread graph; reject any cycle before expansion or full validation. | `O(\|V\| + \|E\|)`; `QUERY_FRAGMENT_CYCLE` (`agent_correctable`) |
| 5 | **Saturating iterative bottom-up fragment-DAG DP:** Evaluate all `FragmentDefinitionNode`s (including unused definitions) and `InlineFragmentNode` nesting to compute post-expansion depth (`<= max_depth`), expanded selection count (`<= max_expanded_selections`), and alias count (`<= max_aliases`) using saturating arithmetic (`min(limit + 1, a + b)`) with early abort. | `O(\|V\| + \|E\|)`; `QUERY_DEPTH_LIMIT_EXCEEDED`, `QUERY_COMPLEXITY_LIMIT_EXCEEDED`, `QUERY_ALIAS_LIMIT_EXCEEDED` (`agent_correctable`) |
| 6 | **Pure-AST operation disambiguation & global/per-tool policy gating:** Normalize `allowed_operation_types` (`None` resolves to policy-permitted `OperationType` set; empty set or unrecognized value fails closed with `OPERATION_TYPE_FORBIDDEN`; can only narrow, never widen `allow_mutations=False` or `subscription` ban). Collect all `OperationDefinitionNode`s: reject zero operations, mismatched `operation_name` on single-operation documents (named mismatch or non-`None` `operation_name` on an anonymous operation), or multi-operation missing/ambiguous/unknown `operation_name` (`OPERATION_AMBIGUOUS`). Enforce `subscription` ban (`OPERATION_TYPE_FORBIDDEN`), `policy.allow_mutations` (`MUTATION_DISABLED`), and per-call `allowed_operation_types` (`OPERATION_TYPE_FORBIDDEN`) across **every** `OperationDefinitionNode` in the document. Scan the entire AST to block `__schema` and `__type` unless `policy.allow_introspection_fields=True` (`INTROSPECTION_FORBIDDEN`). | `O(\|AST\|)`; `OPERATION_AMBIGUOUS`, `OPERATION_TYPE_FORBIDDEN`, `MUTATION_DISABLED`, `INTROSPECTION_FORBIDDEN` (`terminal` or `agent_correctable` per taxonomy) |
| 7 | **Optional static query cost callback:** If `cost_estimator` and `limits.max_query_cost` are configured, invoke `cost_estimator(document, internal_schema, read_only_variables, resolved_operation_name)`. Reject `bool`, negative, `NaN`, or `±inf` scores and callback exceptions fail-closed as `COST_ESTIMATOR_FAILURE` (`terminal`, without leaking exception text); reject score `> max_query_cost` as `QUERY_COST_LIMIT_EXCEEDED`. | Caller-defined; `QUERY_COST_LIMIT_EXCEEDED` (`agent_correctable`) or `COST_ESTIMATOR_FAILURE` (`terminal`) |
| 8 | **Bounded `graphql-core` schema validation:** Run `validate(internal_schema, document, max_errors=limits.max_validation_errors)` via the shim (containing `RecursionError` as `QUERY_DEPTH_LIMIT_EXCEEDED`). | Bounded by `max_errors` & fragment work budget; `QUERY_SCHEMA_VALIDATION_ERROR` (`agent_correctable`) |
| 9 | **Depth-0 root-selection fragment closure policy check:** Across **every** `OperationDefinitionNode` in the document, traverse its `O(\|V\|+\|E\|)` depth-0 fragment closure against its root type (`Query` or `Mutation`)—expanding named fragments, typed inline fragments matching the root type (equality or intersecting `schema.get_possible_types()`), and typeless inline fragments (`... { ... }`) into their enclosing root type. Exempt `__typename` (always allowed) and `__schema`/`__type` (allowed only when `policy.allow_introspection_fields=True`) from allowlist/denylist rejection; enforce `denylist`-over-`allowlist` precedence on every resolved root field. | `O(\|V\| + \|E\|)`; `OPERATION_POLICY_DENIED` (`terminal`) |
| 10 | **Post-validation `variables` key & schema coercion:** Reject undeclared variable keys against the selected operation's `VariableDefinitionNode`s (`VARIABLES_UNDECLARED_KEY`), then invoke `get_variable_values` to verify schema types (`VARIABLES_COERCION_ERROR`, redacting raw `variables` values and emitting variable name and expected type only). Recursively freeze `coerced_variables` (`MappingProxyType`/`tuple`), print `normalized_ast` via `print_ast` (containing `RecursionError` into `QUERY_DEPTH_LIMIT_EXCEEDED`), compute `query_fingerprint` (SHA-256 hex digest of `normalized_ast`), and construct internal-factory-guarded `ValidatedDocument`. | Linear in variables; `VARIABLES_UNDECLARED_KEY`, `VARIABLES_COERCION_ERROR`, `QUERY_DEPTH_LIMIT_EXCEEDED` (`agent_correctable`) |

### 2.3 Data Models & Configuration Schemas
Caller-constructed policy and limit models (`SchemaPolicy`, `SchemaIngestionLimits`, `ValidationLimits`, `CatalogViewLimits`) are frozen Pydantic v2 `BaseModel`s configured with `ConfigDict(frozen=True, extra="forbid")` and strict allowed-value validation to prevent silent typoed security bypasses. Serializable wire, view, `CanonicalError`, and `AuditEvent` models use `ConfigDict(frozen=True, extra="ignore")` for additive-only evolution and tolerant deserialization (RSK-013). Numeric cap fields enforce strict positive finite integers (`>= 1`) and fail closed at construction on invalid values.

| Model / Type | Key Fields & Contract | Purpose |
| :--- | :--- | :--- |
| `OperationType` | `StrEnum`: `QUERY = "query"`, `MUTATION = "mutation"` | Authoritative `schema_engine`-owned operation-type enum (optional `graphql.OperationType` inputs normalized via shim). |
| `SourceKind` | Canonical string constants: `SDL = "sdl"`, `SDL_FILE = "sdl_file"`, `INTROSPECTION = "introspection"` | Identifies constructor origin on `SchemaCatalog.source_kind`. |
| `CostEstimator` | `Protocol`: `__call__(self, document: DocumentNode, schema: GraphQLSchema, variables: Mapping[str, Any], operation_name: str \| None = None) -> int \| float` | Optional static query cost callback receiving read-only `variables` and disambiguated `operation_name`. |
| `SchemaIngestionLimits` | `max_schema_bytes: int = 10_485_760`, `max_schema_tokens: int = 250_000`, `max_schema_comments: int = 50_000`, `max_types: int = 10_000`, `max_fields_per_type: int = 2_000`, `max_args_per_field: int = 256`, `max_json_depth: int = 64`, `max_json_elements: int = 500_000`, `max_oftype_depth: int = 16` | Pre-materialization ingestion bounds for SDL and introspection JSON (`extra="forbid"`). |
| `ValidationLimits` | `max_query_bytes: int = 32_768`, `max_query_tokens: int = 4_096`, `max_query_comments: int = 256`, `max_validation_errors: int = 20`, `max_depth: int = 10`, `max_expanded_selections: int = 200`, `max_aliases: int = 32`, `max_query_cost: int \| None = None`, `max_variables_bytes: int = 65_536`, `max_variables_depth: int = 16`, `max_variables_collection_len: int = 500` | Single-pass offline query and `variables` complexity bounds (`extra="forbid"`). |
| `CatalogViewLimits` | `summary_max_bytes: int = 8_192`, `max_page_bytes: int = 16_384`, `default_page_limit: int = 50`, `max_page_limit: int = 200`, `max_args_per_field: int = 64`, `max_metadata_chars: int = 256` | Context-window and byte bounds for progressive schema navigation outputs (`extra="forbid"`). |
| `SchemaPolicy` | `allow_mutations: bool = False`, `allow_introspection_fields: bool = False`, `query_allowlist: frozenset[str] \| None = None`, `query_denylist: frozenset[str] = frozenset()`, `mutation_allowlist: frozenset[str] \| None = None`, `mutation_denylist: frozenset[str] = frozenset()`, `deprecation_policy: Literal["include", "hide"] = "include"`, `metadata_policy: Literal["omit", "sanitize", "raw"] = "omit"` | Single-source-of-truth root-operation visibility, execution authorization, navigation deprecation filter (`"hide"` filters views only; execution governed by denylist), and metadata sanitization policy (`extra="forbid"`, `denylist` overrides `allowlist`). |
| `OperationSignature` | `name: str`, `operation_type: str` (`"query" \| "mutation"`), `signature: str`, `return_type: str`, `is_deprecated: bool`, `deprecation_reason: str \| None = None`, `description: str \| None = None` | Compact root operation entry (`signature` omits/sanitizes argument `defaultValue` per `metadata_policy`). |
| `OperationSummaryView` | `schema_fingerprint: str`, `schema_version: str \| None`, `operations: tuple[OperationSignature, ...]`, `total_operations: int`, `truncated: bool`, `byte_length: int` | Byte-bounded operation summary (`byte_length` equals exact UTF-8 byte length of canonical JSON serialization). |
| `OperationListPage` | `schema_fingerprint: str`, `items: tuple[OperationSignature, ...]`, `total: int`, `offset: int`, `limit: int`, `has_more: bool` | Paginated root-operation discovery response (`extra="ignore"`). |
| `ArgumentView` / `FieldView` / `InputFieldView` / `EnumValueView` | `ArgumentView` (`name`, `type_repr`, `has_default`, `default_value`, `is_deprecated`, `deprecation_reason`, `description`); `FieldView` (`name`, `type_repr`, `args: tuple[ArgumentView, ...]`, `is_deprecated`, `deprecation_reason`, `description`); `InputFieldView` (`name`, `type_repr`, `has_default`, `default_value`, `is_deprecated`, `deprecation_reason`, `description`); `EnumValueView` (`name`, `is_deprecated`, `deprecation_reason`, `description`) | Distinct frozen depth-1 member schemas (`extra="ignore"`) with `metadata_policy` applied recursively to nested compound defaults and argument `deprecation_reason`. |
| `TypeInspectionView` | `schema_fingerprint: str`, `name: str`, `kind: str`, `description: str \| None`, `fields: tuple[FieldView, ...]`, `input_fields: tuple[InputFieldView, ...]`, `enum_values: tuple[EnumValueView, ...]`, `interfaces: tuple[str, ...]`, `possible_types: tuple[str, ...]`, `total_members: int`, `offset: int`, `limit: int`, `has_more: bool` | Cycle-free depth-1 type view (`OBJECT`/`INTERFACE` paginate `fields`, `INPUT_OBJECT` paginates `input_fields`, `ENUM` paginates `enum_values`, `UNION` paginates `possible_types`, `SCALAR` has `total_members=0`). |
| `ValidatedDocument` | Frozen runtime dataclass (`slots=True`, internal factory guard): `normalized_ast: str`, `query_fingerprint: str`, `operation_name: str \| None`, `operation_type: OperationType`, `coerced_variables: Mapping[str, Any]`, `schema_fingerprint: str`, `policy_fingerprint: str`, `limits_fingerprint: str`, `allowed_operation_types: frozenset[OperationType]` | Immutable single-pass validation token with recursively frozen `coerced_variables`, canonical `normalized_ast`/`query_fingerprint` (RSK-042), and `limits_fingerprint` verified in `O(1)` via `verify_document()`. |
| `ValidationResult` | Frozen runtime dataclass (`slots=True`): `valid: bool`, `document: ValidatedDocument \| None`, `errors: tuple[CanonicalError, ...]`, `schema_fingerprint: str`, `query_fingerprint: str \| None`, `normalized_ast: str \| None` | Non-throwing structured validation outcome (`normalized_ast` and `query_fingerprint` are `None` on Stage 1–5 rejections, populated on Stage 6–10 rejections and passes). |

### 2.4 Authoritative Canonical Error-Code Taxonomy
`schema_engine` is the authoritative owner of the shared canonical error-code taxonomy re-exported by `gql_toolkit` for `planner_controller_agent` (RSK-044). Error categories and codes are string-backed constants (`ErrorCategory` and `ErrorCode` namespaces) rather than closed `Enum`/`Literal` validators so unknown future codes or categories deserialize safely during rolling upgrades or rollbacks: unrecognized deserialized `category` values fall back to `ErrorCategory.UNKNOWN` (`"unknown"`) with `retryable=False` (RSK-046). `SchemaEngineError(Exception)` wraps `.error: CanonicalError` for throwing `SchemaCatalog` / navigation boundaries.

* **Canonical Categories (`ErrorCategory` constants):** `TERMINAL = "terminal"`, `AGENT_CORRECTABLE = "agent_correctable"`, `TRANSPORT_RETRYABLE = "transport_retryable"`, `UNKNOWN = "unknown"` (RSK-008, RSK-046).
* **`CanonicalError` (frozen Pydantic v2 model, `extra="ignore"`):** `code: str`, `category: str`, `message: str`, `retryable: bool = False` (`True` strictly when `category == ErrorCategory.TRANSPORT_RETRYABLE`), `details: dict[str, Any]` (`default_factory=dict`), `schema_version: str = "1"`. Raw `variables` values, raw exception text (`str(exc)`), tracebacks, and OS filesystem paths are redacted from `message` and `details`.

| `ErrorCode` Constant | Category (`retryable`) | Trigger / Scope |
| :--- | :--- | :--- |
| `SCHEMA_INGESTION_ERROR` | `terminal` (`False`) | Unreadable/invalid SDL or malformed introspection JSON payload (OS paths/raw exceptions redacted). |
| `SCHEMA_LIMIT_EXCEEDED` | `terminal` (`False`) | Breach of `max_schema_bytes`, `max_schema_tokens`, `max_schema_comments`, `max_types`, `max_fields_per_type`, `max_args_per_field`, `max_json_depth`, `max_json_elements`, `max_oftype_depth`, or ingestion `RecursionError`. |
| `SCHEMA_TYPE_NOT_FOUND` | `agent_correctable` (`False`) | `inspect_type` target does not exist, is a `__`-prefixed introspection type, is `schema.subscription_type`, or is `schema.mutation_type` when mutations are disabled/empty. |
| `INVALID_NAVIGATION_ARGUMENT` | `agent_correctable` (`False`) | Negative `offset`, `limit < 1`, `max_bytes < 1`, or invalid `operation_type` on navigator methods. |
| `QUERY_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Raw `query` exceeds `max_query_bytes` or is empty. |
| `QUERY_SYNTAX_ERROR` | `agent_correctable` (`False`) | GraphQL syntax/parse failure. |
| `QUERY_TOKEN_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Lexer token or comment count exceeds `max_query_tokens` / `max_query_comments`. |
| `QUERY_FRAGMENT_ERROR` | `agent_correctable` (`False`) | Duplicate fragment definition or unknown fragment spread. |
| `QUERY_FRAGMENT_CYCLE` | `agent_correctable` (`False`) | Cyclic fragment spread detected before full validation. |
| `QUERY_DEPTH_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Post-expansion depth exceeds `max_depth`, or `RecursionError` contained during `parse()`, `validate()`, or `print_ast()`. |
| `QUERY_COMPLEXITY_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Post-expansion selection count exceeds `max_expanded_selections`. |
| `QUERY_ALIAS_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Post-expansion alias count exceeds `max_aliases`. |
| `QUERY_COST_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | Optional `cost_estimator` score exceeds `max_query_cost`. |
| `COST_ESTIMATOR_FAILURE` | `terminal` (`False`) | `cost_estimator` raised an unhandled exception or returned a `bool`, negative, `NaN`, or infinite score (raw exception text redacted). |
| `QUERY_SCHEMA_VALIDATION_ERROR` | `agent_correctable` (`False`) | `graphql-core` `validate(max_errors=...)` schema rule violations. |
| `OPERATION_AMBIGUOUS` | `agent_correctable` (`False`) | Missing operations, single-operation `operation_name` mismatch, or multi-operation missing/ambiguous/unknown `operation_name`. |
| `MUTATION_DISABLED` | `terminal` (`False`) | Any mutation operation submitted when `policy.allow_mutations` is `False`. |
| `OPERATION_TYPE_FORBIDDEN` | `terminal` (`False`) | `subscription` submitted, invalid/empty `allowed_operation_types`, or any operation violates per-call `allowed_operation_types`. |
| `INTROSPECTION_FORBIDDEN` | `terminal` (`False`) | `__schema` or `__type` meta-field used anywhere in AST when `policy.allow_introspection_fields` is `False`. |
| `OPERATION_POLICY_DENIED` | `terminal` (`False`) | Root `Query`/`Mutation` field excluded by allowlist or matched by denylist. |
| `VARIABLES_INVALID_STRUCTURE` | `agent_correctable` (`False`) | `variables` is not a strict JSON-compatible mapping (or contains cycles/`NaN`/`±inf`/non-string keys). |
| `VARIABLES_LIMIT_EXCEEDED` | `agent_correctable` (`False`) | `variables` exceeds byte, iterative depth, or collection-length caps. |
| `VARIABLES_UNDECLARED_KEY` | `agent_correctable` (`False`) | `variables` contains key(s) not declared on the selected operation. |
| `VARIABLES_COERCION_ERROR` | `agent_correctable` (`False`) | `get_variable_values` schema type/non-null coercion failure (raw `variables` values redacted; variable name and expected type only). |
| `AUDIT_HOOK_FAILURE` | `terminal` (`False`) | Audit hook raised when `fail_closed_audit=True` (raw exception text redacted). |
| `VALIDATED_DOCUMENT_MISMATCH` | `terminal` (`False`) | `ValidatedDocument` fails internal guard, snapshot/policy/limits fingerprint match, or `allowed_operation_types` verification. |
| `TRANSPORT_ERROR` | `transport_retryable` (`True`) | Reserved downstream HTTP/transport failure. |
| `TRANSPORT_TIMEOUT` | `transport_retryable` (`True`) | Reserved downstream request timeout. |
| `TRANSPORT_RATE_LIMITED` | `transport_retryable` (`True`) | Reserved downstream HTTP 429 / rate limit. |
| `RESPONSE_TRUNCATED` | `terminal` (`False`) | Reserved downstream HTTP response size limit exceeded. |
| `RESPONSE_INVALID_JSON` | `terminal` (`False`) | Reserved downstream malformed GraphQL JSON response. |
| `AUTH_PROVIDER_ERROR` | `terminal` (`False`) | Reserved downstream credential/auth provider failure. |
| `MUTATION_APPROVAL_REJECTED` | `terminal` (`False`) | Reserved downstream human-in-the-loop mutation denial. |
| `MUTATION_APPROVAL_ERROR` | `terminal` (`False`) | Reserved downstream human-in-the-loop interrupt failure. |
| `MUTATION_OUTCOME_AMBIGUOUS` | `terminal` (`False`) | Reserved downstream ambiguous post-dispatch mutation outcome. |
| `AGENT_BUDGET_EXHAUSTED` | `terminal` (`False`) | Reserved downstream planner/controller turn or budget exhaustion. |

### 2.5 Audit & Telemetry Hook Contract
`AuditEvent` (frozen Pydantic v2 model, `extra="ignore"`) carries `event_type: str` (`"schema_loaded"`, `"schema_ingestion_failed"`, `"validation_denied"`, `"validation_passed"`), `correlation_id: str | None`, `schema_fingerprint: str | None`, `operation_name: str | None`, `operation_type: str | None`, `query_fingerprint: str | None`, `error_codes: tuple[str, ...]`, `details: dict[str, Any]` (`default_factory=dict`), and `timestamp_utc: datetime`, strictly excluding credentials, raw `variables` values, raw exception text, and OS filesystem paths (RSK-012). `AuditHook = Callable[[AuditEvent], None]` defaults to fail-open (`fail_closed_audit=False` on `SchemaCatalog` factories and `QueryValidator.__init__`, suppressing hook exceptions); when `fail_closed_audit=True` (RSK-041):
* **Ingestion (`from_sdl`, `from_sdl_file`, `from_introspection`):** Hook failure raises `SchemaEngineError` wrapping `AUDIT_HOOK_FAILURE` (`terminal`).
* **Validation (`"validation_passed"`):** Hook failure revokes the `ValidatedDocument` and returns `ValidationResult(valid=False, document=None, errors=(AUDIT_HOOK_FAILURE,), ...)`.
* **Validation (`"validation_denied"`):** Hook failure appends `AUDIT_HOOK_FAILURE` (`terminal`) to `ValidationResult.errors`.

### 2.6 System Invariants
* **INV-1 (Pre-Materialization Bounded Iterative Ingestion — upholds `CINV-4`):** SDL and introspection inputs pass iterative byte, token/comment, JSON depth/element, type/member/arg count, `ofType` depth, and `RecursionError` containment checks before `GraphQLSchema` materialization (Section 2.2, RSK-003, RSK-035).
* **INV-2 (Atomic Immutable Snapshot & Policy Binding — upholds `CINV-3`):** `SchemaCatalog` keeps `GraphQLSchema` internal and exposes deterministic `schema_fingerprint` (over `lexicographic_sort_schema()` with branch-stable shim formatting) and `policy_fingerprint` (canonical sorted JSON excluding operational telemetry toggles) for atomic cache/checkpoint invalidation (RSK-009, RSK-045).
* **INV-3 (Linear Pre-Validation Complexity Guards & Early AST Policy — upholds `CINV-1`):** Candidate queries pass Stage 1–5 iterative `variables`/parse/fragment/saturating-DAG-DP bounds (covering unused fragments and inline-fragment depth) and Stage 6 pure-AST disambiguation/policy gating before Stage 7 `cost_estimator` and Stage 8 `validate(max_errors=...)` (Section 2.2, RSK-001, RSK-054).
* **INV-4 (AST-Wide Introspection Ban, Disambiguation & Per-Tool Gating — upholds `CINV-1`, `CINV-3`):** `subscription` is unconditionally banned, `__schema`/`__type` are blocked AST-wide unless opted in, single- and multi-operation `operation_name` mismatches fail closed, and global/per-call `OperationType` bounds are enforced across every `OperationDefinitionNode` without widening `allow_mutations=False` (RSK-002, RSK-030).
* **INV-5 (Root-Operation Catalog–Execution Parity Over Depth-0 Closure — upholds `CINV-3`):** Root `Query`/`Mutation` `denylist`-over-`allowlist` rules and `allow_mutations` produce identical visibility in `reduced_operation_summary`, `list_operations`, and root-type-keyed `inspect_type` as authorization in Stage 9 depth-0 fragment closure (covering named, typed, and typeless inline fragments across every operation, exempting `__typename` and opted-in `__schema`/`__type`) (RSK-017, RSK-055).
* **INV-6 (Two-Stage Ordered `variables` Validation — upholds `CINV-1`):** Iterative structural/cycle/JSON-type/byte `variables` bounds execute pre-parse in Stage 1, while undeclared-key rejection and `get_variable_values` schema coercion execute post-`validate()` in Stage 10 with raw values redacted on error (RSK-007, RSK-033).
* **INV-7 (Default-On Schema Metadata Sanitization — upholds `CINV-4`):** Externally sourced `description`, `deprecationReason`, and `defaultValue` literals (including operation signatures, argument deprecation reasons, and nested `InputObject`/`List` defaults) are omitted (`metadata_policy="omit"`) by default or sanitized/capped (`"sanitize"`) across all views unless `"raw"` is configured (RSK-005, RSK-038).
* **INV-8 (Byte-Bounded Summary & Paginated Depth-1 Navigation — upholds `CINV-4`):** `reduced_operation_summary` strictly caps canonical JSON `byte_length <= summary_max_bytes` with exact `total_operations`/`truncated`, and `list_operations`/`inspect_type` enforce depth-1 pagination (`max_page_limit`, `max_page_bytes`, `max_args_per_field`) without recursive child expansion (RSK-047).
* **INV-9 (Single-Pass `ValidatedDocument` Token Integrity — upholds `CINV-1`):** `ValidatedDocument` keeps `DocumentNode` internal, recursively freezes `coerced_variables`, binds `schema_fingerprint`, `policy_fingerprint`, `limits_fingerprint`, `allowed_operation_types`, `normalized_ast`, and `query_fingerprint` behind an internal factory guard, and exposes `O(1)` `QueryValidator.verify_document()` (RSK-048).
* **INV-10 (Offline Zero-Network Determinism):** `schema_engine` performs zero network I/O and imports no transport or LangChain/LangGraph packages; identical inputs and policies yield byte-identical fingerprints, views, and validation verdicts.

### 2.7 External Versions & Packaging Baseline
`schema_engine` is packaged under distribution name `langchain-graphql` using PEP 517 build backend `hatchling`, `src/langchain_graphql/` package layout (with PEP 561 `src/langchain_graphql/py.typed`), PEP 735 `[dependency-groups]` for dev/test/lint tooling, `Requires-Python >= 3.11`, and pure-Python `py3-none-any` wheel distribution across `Linux`, `macOS`, and `Windows` (`x86_64`/`arm64`) with CI verification across `graphql-core` `3.2.14` and `3.3.2+` (RSK-019, RSK-021, RSK-050).

| Dependency / Runtime | Specifier | Verified Current Stable | Source URL | Usage in `schema_engine` |
| :--- | :--- | :--- | :--- | :--- |
| Python | `>=3.11` | 3.11–3.15 supported | https://devguide.python.org/versions/ | Core runtime floor (`src/langchain_graphql/schema_engine/`). |
| `graphql-core` | `>=3.2.14,!=3.3.0,!=3.3.1` | `3.3.2` (active) / `3.2.14` (maintenance) | https://github.com/graphql-python/graphql-core/releases | Comment-safe `parse(max_lexical_tokens=..., max_comments=...)` (with `max_tokens` fallback only if absent), `build_ast_schema`, `build_client_schema`, `validate_schema`, `lexicographic_sort_schema`, `validate(max_errors=...)`, `print_ast`, and `get_variable_values`, isolated behind internal `3.2.x`/`3.3.x` shim. |
| `pydantic` | `>=2.0` | `2.14.4` | https://pypi.org/project/pydantic/ | Frozen `BaseModel` (`extra="forbid"` for policy/limits; `extra="ignore"` for views, `CanonicalError`, and `AuditEvent`). |

---

## 3. Scope Boundaries, Non-Goals & Deferred Options

### 3.1 Scope Boundaries & Non-Goals
* **Out of Scope / Non-Goals:**
  * Live HTTP introspection fetching, endpoint pinning, auth headers, or `httpx` streaming transport (owned by `gql_executor`).
  * `langchain-core` `BaseToolkit`/`BaseTool` wrappers or `RunnableConfig` translation (owned by `gql_toolkit`).
  * LangGraph Planner/Controller execution, retry loops, or prompt-level text delimiters (owned by `planner_controller_agent`).
  * GraphQL `subscription` support, vendor extensions (Apollo Federation, APQ, Relay auto-pagination), and nested `Type.field` client-side allowlists/denylists.
  * Built-in `@cost` directive DSL (caller supplies optional `cost_estimator` callback if needed) and multi-tenant catalog cache managers.

### 3.2 Deferred Options

| Option | Status | Rationale |
| :--- | :--- | :--- |
| Multi-hop iterative BFS type inspection (`inspect_type(..., max_depth=N)`) | Deferred | Depth-1 paginated inspection eliminates `O(b^d)` diamond blowup, simplifies pagination/truncation semantics, and keeps prompts compact; multi-hop BFS can be added additively later if real workflows show excessive `inspect_type` round-trips. |
| Built-in weighted GraphQL `@cost` directive calculator | Deferred | Generic public GraphQL schemas lack standardized cost directives; an optional `cost_estimator` callback satisfies static cost governance without inventing a proprietary DSL. |
| Nested `Type.field` client-side allowlists/denylists | Deferred | Root `Query`/`Mutation` filtering provides clean 1:1 OpenAPI parity without cyclic type-pruning edge cases (empty types, non-null input fields), leaving nested field authorization to the upstream GraphQL server. |
| `graphql-core` built-in `print_type` raw SDL output for `inspect_type` | Adapted | `graphql-core`'s `print_type` cannot paginate wide types (100+ fields) or enforce `metadata_policy` sanitization on descriptions/`defaultValue`; `schema_engine` adopts `print_type`'s single-type depth-1 semantics via structured paginated `TypeInspectionView` models instead. |

---

## 4. Implementation Plan & Verification Strategy

### 4.1 Deliverable Status

| Done | Deliverable | Test Tier |
| :--- | :--- | :--- |
| [x] | `pyproject.toml` | `linter` |
| [x] | `src/langchain_graphql/py.typed` | `linter` |
| [x] | `src/langchain_graphql/schema_engine/` | `unit` |
| [x] | `SchemaCatalog` | `unit` |
| [x] | `QueryValidator` | `unit` |
| [x] | `SchemaPolicy & Limits` (`SchemaPolicy`, `SchemaIngestionLimits`, `ValidationLimits`, `CatalogViewLimits`) | `unit` |
| [x] | `Catalog Views` (`OperationSignature`, `OperationSummaryView`, `OperationListPage`, `ArgumentView`, `FieldView`, `InputFieldView`, `EnumValueView`, `TypeInspectionView`) | `unit` |
| [x] | `ValidatedDocument & ValidationResult` | `unit` |
| [x] | `SchemaEngineError & Error Taxonomy` (`SchemaEngineError`, `CanonicalError`, `ErrorCategory`, `ErrorCode`) | `unit` |
| [x] | `OperationType, SourceKind & CostEstimator` | `unit` |
| [x] | `AuditEvent & AuditHook` | `unit` |

### 4.2 Invariant & Requirement Coverage Table

| ID | Requirement / Invariant | Primary Verification Tier | Grading / Verification Policy |
| :--- | :--- | :--- | :--- |
| `INV-1` | Pre-materialization bounded iterative schema ingestion & `RecursionError` containment (`CINV-4`) | `unit` | Deterministic Assertion |
| `INV-2` | Atomic immutable `SchemaCatalog` snapshot & deterministic `schema_fingerprint`/`policy_fingerprint` binding (`CINV-3`) | `unit` | Deterministic Assertion |
| `INV-3` | Linear pre-validation bounds (`max_lexical_tokens`/`max_comments`), fragment integrity/cycles, saturating DAG DP, early AST policy & optional cost (`CINV-1`) | `unit` | Deterministic Assertion |
| `INV-4` | Unconditional `subscription` ban, AST-wide `__schema`/`__type` ban, single/multi-operation disambiguation & non-escalating `allowed_operation_types` across all operations (`CINV-1`, `CINV-3`) | `unit` | Deterministic Assertion |
| `INV-5` | Root `Query`/`Mutation` catalog–execution parity (including `inspect_type` root-type identity & typeless inline fragments in depth-0 closure) (`CINV-3`) | `unit` | Deterministic Assertion |
| `INV-6` | Two-stage ordered `variables` validation (iterative pre-parse structural/byte/cycle checks; post-`validate()` undeclared keys & redacted coercion) (`CINV-1`) | `unit` | Deterministic Assertion |
| `INV-7` | Default-on schema metadata omission/sanitization across `description`, `deprecationReason`, `defaultValue`, signatures & nested compound defaults (`CINV-4`) | `unit` | Deterministic Assertion |
| `INV-8` | Byte-bounded `reduced_operation_summary` (`byte_length <= max_bytes`, `total_operations`, `truncated`) & byte/count-bounded depth-1 pagination (`CINV-4`) | `unit` | Deterministic Assertion |
| `INV-9` | Single-pass immutable `ValidatedDocument` token (factory-guarded, recursively frozen `coerced_variables`, `limits_fingerprint`, `O(1)` `verify_document()`) (`CINV-1`) | `unit` | Deterministic Assertion |
| `INV-10` | Pure offline zero-network determinism and zero transport/framework imports | `unit` | Deterministic Assertion |
| `G-1` | Bounded offline SDL/introspection ingestion, tolerant spec normalization, `SourceKind`, UTC `loaded_at_utc`, and immutable snapshots | `unit` | Deterministic Assertion |
| `G-2` | Cycle-free depth-1 progressive navigation, `deprecation_policy`, `INVALID_NAVIGATION_ARGUMENT`, and default metadata sanitization | `unit` | Deterministic Assertion |
| `G-3` | Linear pre-validation complexity guards, `CostEstimator` Protocol/fail-closed config, and `graphql-core` `3.2.x`/`3.3.x` shim | `unit` | Deterministic Assertion |
| `G-4` | Pure-AST policy gating, root fragment closure across every operation, and `ValidatedDocument` token emission | `unit` | Deterministic Assertion |
| `G-5` | Ordered two-stage `variables` validation, coercion, and recursive freezing | `unit` | Deterministic Assertion |
| `G-6` | Authoritative `SchemaEngineError`/`CanonicalError`/`ErrorCode` taxonomy, `extra="forbid"` vs. `extra="ignore"` split, redaction, and `AuditHook` isolation | `unit` | Deterministic Assertion |
| `G-7` | Pure-Python packaging baseline (`pyproject.toml` per Section 2.7, PEP 561 `py.typed`, strict typing & lint hygiene) | `linter` | Deterministic Assertion |

### 4.3 Verification Plan & Evaluation Harness Architecture

#### 4.3.1 Offline Verification Plan
* **Unit Tests (`unit`):** Run `pytest` offline across a dual-branch matrix (`graphql-core==3.2.14` and `graphql-core>=3.3.2` on Python `>= 3.11`) verifying `INV-1`–`INV-10` and `G-1`–`G-6`:
  * *Ingestion & Snapshots (`INV-1`, `INV-2`, `G-1`):* Iterative pre-`json.loads()`/pre-`build_ast_schema()` bounds on oversized, cyclic, `Mapping`, `extend type`, and `ofType`-bombed inputs; `RecursionError` containment; tolerant spec normalization; `SourceKind` and UTC `loaded_at_utc`; `3.2.14` vs. `3.3.2+` `schema_fingerprint` parity and `PYTHONHASHSEED`-independent `policy_fingerprint`.
  * *Navigation & Sanitization (`INV-5`, `INV-7`, `INV-8`, `G-2`):* `reduced_operation_summary` canonical UTF-8 `byte_length` cap, `list_operations`/`inspect_type` `max_page_bytes` truncation and `INVALID_NAVIGATION_ARGUMENT`, root-type-keyed `inspect_type` visibility, `deprecation_policy` (`"include"|"hide"`), and uniform `metadata_policy` across signatures, argument deprecation reasons, and nested compound defaults.
  * *Validation, Policy & `variables` (`INV-3`–`INV-6`, `INV-9`, `G-3`–`G-5`):* Stage 1 iterative `variables` cycle/depth/byte checks; Stage 2 `max_lexical_tokens`/`max_comments` and `RecursionError`; Stage 3–5 fragment integrity/cycles and saturating DAG DP (unused fragments & inline nesting); Stage 6 pure-AST gating before Stage 7–8 `cost_estimator`/`validate()`; multi-operation smuggling and typeless inline fragments; two-stage `variables` coercion with redaction; `ValidatedDocument` recursive immutability, factory guard, and `verify_document()`.
  * *Taxonomy, Audit & Isolation (`INV-10`, `G-6`):* `extra="forbid"` vs. `extra="ignore"` enforcement, `ErrorCategory.UNKNOWN` fallback, `SchemaEngineError`, fail-open vs. `fail_closed_audit=True` revocation/containment without raw exception/OS path leaks, and import-boundary assertions confirming zero network I/O and zero `httpx`/`langchain_core`/`langgraph` imports inside `schema_engine`.
* **Static Linters & Packaging Checks (`linter`):** Run `ruff check`, `ruff format --check`, `mypy --strict src/langchain_graphql/schema_engine`, and `pyproject.toml` / `py3-none-any` wheel metadata inspection verifying the Section 2.7 packaging baseline (`langchain-graphql`, `hatchling`, `src/langchain_graphql/` + `py.typed`, `Requires-Python >= 3.11`, and PEP 735 `[dependency-groups]`).

#### 4.3.2 Behavioral Evaluation Harness Architecture
Eval Scope: None (Purely Deterministic Cut — Verified 100% via Offline Unit Tests and Static Linters)


