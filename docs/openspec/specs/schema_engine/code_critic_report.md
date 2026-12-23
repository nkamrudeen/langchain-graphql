---
sdd_report_id: CCR-schema_engine
sdd_subsystem_id: schema_engine
sdd_status: OK
sdd_code_verdict: CHANGES_REQUESTED
active_agents:
  - sdd_egm_code_auditor_authenticity
  - sdd_egm_code_auditor_security
  - sdd_egm_code_auditor_runtime_resilience
  - sdd_egm_code_auditor_general
  - sdd_egm_code_auditor_contract_readability
dropped_agents: []
iteration: 1
---

# Code Critic Swarm Report: `schema_engine` (Iteration 1)

## 1. Executive Summary

* **Verdict**: `CHANGES_REQUESTED` (`4` Blockers, `17` Majors, `8` Nits)
* **Swarm Status**: `OK` (`5` active critics completed with zero dropouts; `2` critics upstream-pruned with `🟢 FAST_PASS`)
* **Pruned Lenses (Upstream Pre-Dispatch)**:
  * `sdd_egm_code_auditor_agentic_security`: `🟢 FAST_PASS: No prompts or GenAI SDK integrations detected` (`design.md` declares `Eval Scope: None` and `TargetProductionFiles` contains zero prompt/skill/agent blueprint files).
  * `sdd_egm_code_auditor_prompt_governance`: `🟢 FAST_PASS: No prompts or GenAI SDK integrations detected` (`design.md` declares `Eval Scope: None` and `TargetProductionFiles` contains zero prompt/skill/agent blueprint files).
* **Key Assessment**: `schema_engine` implements genuine, non-stubbed offline GraphQL schema ingestion, depth-1 progressive navigation, and a 10-stage offline validation pipeline backed by authentic non-mocked unit tests. However, cross-lens auditing identified **4 Blocker defects** that defeat core security, authorization, and fail-closed boundary invariants (`INV-1`, `INV-4`, `INV-9`):
  1. A parser differential between `scan_json_text_limits()` and Python's `json.loads()` allows `NaN`/`Infinity`/`-Infinity` tokens in introspection JSON to completely bypass pre-materialization `max_json_depth` and `max_json_elements` bounds (`CODE-001`).
  2. `QueryValidator.verify_document()` checks only `doc.operation_type` and ignores `doc.allowed_operation_types`, permitting a multi-operation document containing an unselected mutation to pass query-only verification (`CODE-002`).
  3. Adversarial >4300-digit integers and lone UTF-16 surrogates raise uncaught `ValueError` and `UnicodeEncodeError`, crashing top-level public entrypoints including the non-throwing `QueryValidator.validate()` boundary (`CODE-003`).
  4. Non-iterable `directives[].locations` in introspection payloads raises an uncaught `TypeError` outside error containment, bypassing `SchemaEngineError` and failure audit dispatch (`CODE-004`).

---

## 2. Findings Matrix

| ID | Severity | Contributing Lenses | Location | One-Line Summary |
| :--- | :--- | :--- | :--- | :--- |
| `CODE-001` | 🔴 Blocker | `authenticity / general / security` | `_ingestion.py:565-593`, `_json_guards.py:232-238` | `NaN`/`Infinity` JSON constants bypass pre-`json.loads()` depth and element limits |
| `CODE-002` | 🔴 Blocker | `authenticity / general / security` | `validator.py:660-700` (`QueryValidator.verify_document`) | `verify_document()` ignores `doc.allowed_operation_types`, allowing multi-op mutations |
| `CODE-003` | 🔴 Blocker | `general / runtime_resilience / security` | `_json_guards.py:242-255`, `validator.py:213-220`, `_ingestion.py:183,581` | Huge integers and UTF-16 surrogates crash public entrypoints with uncaught errors |
| `CODE-004` | 🔴 Blocker | `authenticity / general / runtime_resilience / security` | `_ingestion.py:519-530` (`_normalize_introspection_directives`) | Non-iterable `directives[].locations` raises uncaught `TypeError` in `from_introspection()` |
| `CODE-005` | 🟡 Major | `security` | `validator.py:496-503` (`QueryValidator.validate`) | Stage 8 schema validation leaks denied root fields and hidden types |
| `CODE-006` | 🟡 Major | `security` | `validator.py:372-383`, `_audit.py:48-58` | Non-string `operation_name` raises `ValidationError` when `audit_hook` is configured |
| `CODE-007` | 🟡 Major | `runtime_resilience` | `validator.py:242-254,464-480,548-563`, `catalog.py:199-218` | Narrow `RecursionError` handlers miss wrapped `graphql-core` nesting errors |
| `CODE-008` | 🟡 Major | `security` | `_graphql_compat.py:155-158` (`coerce_variable_values`) | Unrecognized `get_variable_values()` return shape fails open with empty dict |
| `CODE-009` | 🟡 Major | `security` | `pyproject.toml:10-13` (`[project].dependencies`) | `pydantic>=2.0` permits versions vulnerable to `CVE-2024-3772` |
| `CODE-010` | 🟡 Major | `authenticity` | `_ingestion.py:127-261`, `_json_guards.py:317-384` | Untested UTF-8, SDL directive/arg, and `Mapping` introspection error branches |
| `CODE-011` | 🟡 Major | `contract_readability` | `validator.py:199-667` (`QueryValidator.validate`) | 469-line `QueryValidator.validate()` exceeds single-screen layout rule |
| `CODE-012` | 🟡 Major | `contract_readability` | `_json_guards.py:63-521` | Repeated DFS traversal logic and oversized functions in `_json_guards.py` |
| `CODE-013` | 🟡 Major | `contract_readability` | `_ingestion.py:352-490,532-672` | Duplicated JSON scan/decode blocks and oversized functions in `_ingestion.py` |
| `CODE-014` | 🟡 Major | `contract_readability` | `catalog.py:708-724,769-795,809-972` | Oversized `inspect_type()` and repeated byte-budget binary search loop |
| `CODE-015` | 🟡 Major | `contract_readability` | `catalog.py:250-385,688-972` | Public `SchemaCatalog` method doc comments omit `Args:` and/or `Returns:` |
| `CODE-016` | 🟡 Major | `contract_readability` | `validator.py:199-215,669-679` | Public `QueryValidator` method doc comments omit `Args:` |
| `CODE-017` | 🟡 Major | `contract_readability` | `errors.py:125-142` (`make_canonical_error`) | Public `make_canonical_error` doc comment omits inputs and result |
| `CODE-018` | 🟡 Major | `contract_readability` | `models.py:275-307` (`build_validated_document`, `has_valid_factory_token`) | Public helper doc comments omit inputs and result in `models.py` |
| `CODE-019` | 🟡 Major | `contract_readability` | `_ingestion.py:218-657` | Abbreviated identifier names violate readability rules in `_ingestion.py` |
| `CODE-020` | 🟡 Major | `contract_readability` | `catalog.py:280-898` | Abbreviated identifier names violate readability rules in `catalog.py` |
| `CODE-021` | 🟡 Major | `contract_readability` | `validator.py:71-631` | Abbreviated identifier names violate readability rules in `validator.py` |
| `CODE-022` | 🟢 Nit | `authenticity` | `validator.py:91-97` (`_redact_coercion_errors`) | Fallback variable-name scan can misattribute prefix-overlapping names |
| `CODE-023` | 🟢 Nit | `runtime_resilience` | `_audit.py:58-65` (`dispatch_audit_event`) | Fail-open audit hook exceptions are suppressed without diagnostic logging |
| `CODE-024` | 🟢 Nit | `security` | `_json_guards.py:313-356`, `validator.py:194-199`, `_ingestion.py:183,581` | Unnecessary pre-allocation and stack growth on oversized `Mapping`/`str` inputs |
| `CODE-025` | 🟢 Nit | `security` | `catalog.py:759,840` (`list_operations`, `inspect_type`) | Non-string `search`/`field_filter` arguments raise `AttributeError` |
| `CODE-026` | 🟢 Nit | `contract_readability` | `_ast_analysis.py:114,249,391-502,560` | Borderline long function and abbreviated names in `_ast_analysis.py` |
| `CODE-027` | 🟢 Nit | `contract_readability` | `_json_guards.py:20,548` | Abbreviated names `_NUMBER_CONT_CHARS` and `meta` in `_json_guards.py` |
| `CODE-028` | 🟢 Nit | `contract_readability` | `_metadata.py:93,134` | Abbreviated local variable name `meta` in `_metadata.py` |
| `CODE-029` | 🟢 Nit | `contract_readability` | `_graphql_compat.py:76` (`is_recursion_or_nesting_error`) | Abbreviated parameter name `exc` in `_graphql_compat.py` |

---

### [🔴 Blocker] CODE-001: `NaN`/`Infinity`/`-Infinity` JSON Constants Bypass Pre-`json.loads()` Depth and Element Guards
* **Location**: `src/langchain_graphql/schema_engine/_ingestion.py:565-593` (`ingest_introspection_schema`), `src/langchain_graphql/schema_engine/_json_guards.py:41-59,232-238` (`_skip_json_primitive`, `scan_json_text_limits`)
* **Contributing Lenses**: `authenticity / general / security`
* **Verbatim Evidence**:
  ```python
  # src/langchain_graphql/schema_engine/_json_guards.py:232-238
            else:
                next_index = _skip_json_primitive(raw_text, index)
                if next_index < 0:
                    return
                state_stack[-1] = next_parent_state
                index = next_index
  ```
  ```python
  # src/langchain_graphql/schema_engine/_ingestion.py:565-572
        scan_json_text_limits(
            decoded_text,
            max_depth=limits.max_json_depth,
            max_elements=limits.max_json_elements,
        )
        try:
            loaded = json.loads(decoded_text)
  ```
* **What's Wrong**:
  1. `scan_json_text_limits()` exits early (`return`) whenever `_skip_json_primitive()` encounters an unrecognized token, assuming Python's `json.loads()` will reject the document at that offset.
  2. However, Python's `json.loads()` accepts non-RFC-8259 JavaScript constants (`NaN`, `Infinity`, `-Infinity`) by default unless `parse_constant` is overridden. An untrusted introspection `str` or `bytes` payload starting with `{"_": NaN, ...}` (or `Infinity`/`-Infinity`) causes `scan_json_text_limits()` to return immediately, after which `json.loads()` parses and materializes the rest of the payload with zero `max_json_depth` or `max_json_elements` enforcement.
  3. Concrete exploits:
     * A payload such as `'{"x": NaN, "bomb": ' + '[' * 50 + '1' + ']' * 50 + ', "__schema": {...}}'` under `SchemaIngestionLimits(max_json_depth=10, max_json_elements=20)` is accepted and builds a valid `SchemaCatalog`, defeating `INV-1` and diverging from `validate_introspection_mapping_limits()` (which rejects `NaN`/`±inf`).
     * A payload such as `{"_": NaN, "a": [0,0,0,...,0]}` (~5.2M elements within the 10 MB `max_schema_bytes` cap) completely bypasses `max_json_elements=500_000` and allocates multi-million-element Python lists inside `json.loads()`.
* **How to Fix**:
  1. Pass a fail-closed `parse_constant` callback to every `json.loads(..., parse_constant=_reject_json_constant)` call in `ingest_introspection_schema()` (both `bytes` and `str` paths) that unconditionally raises `ValueError("Invalid JSON constant.")`, mapping immediately to `SchemaEngineError(SCHEMA_INGESTION_ERROR)` before traversing subsequent tokens.
  2. Raise `SchemaEngineError(SCHEMA_INGESTION_ERROR)` directly inside `scan_json_text_limits()` on unrecognized tokens instead of silently returning early so scanner/parser differentials can never disable pre-materialization bounds.
* **Tests to Add**: Add unit tests in `tests/schema_engine/test_ingestion_and_snapshots.py` passing `str` and `bytes` introspection payloads containing `NaN`, `Infinity`, and `-Infinity` (both standalone and preceding deep nesting / excess elements) and asserting `SchemaEngineError(SCHEMA_INGESTION_ERROR)`.

---

### [🔴 Blocker] CODE-002: `QueryValidator.verify_document()` Ignores `doc.allowed_operation_types`, Permitting Multi-Operation Mutations Under Read-Only Verification
* **Location**: `src/langchain_graphql/schema_engine/validator.py:660-700` (`QueryValidator.verify_document`)
* **Contributing Lenses**: `authenticity / general / security`
* **Verbatim Evidence**:
  ```python
        effective_allowed, allowed_error = resolve_allowed_operation_types(
            self._catalog.policy,
            allowed_operation_types,
        )
        if (
            allowed_error is not None
            or effective_allowed is None
            or not effective_allowed
            or doc.operation_type not in effective_allowed
        ):
            return make_canonical_error(
                ErrorCode.OPERATION_TYPE_FORBIDDEN,
                ErrorCategory.TERMINAL,
                "ValidatedDocument operation type is not permitted by allowed_operation_types.",
            )
  ```
* **What's Wrong**:
  1. Design Section 2.2, `INV-4`, and `INV-9` specify that `ValidatedDocument` binds `allowed_operation_types`, that Stage 6 enforces `allowed_operation_types` across every `OperationDefinitionNode` in the document, and that `verify_document()` enforces `allowed_operation_types` in `O(1)` at downstream executor boundaries.
  2. Although `validate()` stores `op_context.effective_allowed_types` on `ValidatedDocument.allowed_operation_types`, `verify_document()` checks only `doc.operation_type not in effective_allowed` and never inspects `doc.allowed_operation_types` (nor the set of operation types present in the document).
  3. Under `SchemaPolicy(allow_mutations=True)`, validating `"query SafeRead { ping } mutation DangerousWrite { deleteAll }"` with `operation_name="SafeRead"` and `allowed_operation_types=None` produces a token with `doc.operation_type == OperationType.QUERY`, `doc.allowed_operation_types == frozenset({OperationType.QUERY, OperationType.MUTATION})`, and `doc.normalized_ast` still containing `mutation DangerousWrite`. Passing that token to a read-only caller running `verify_document(doc, allowed_operation_types={OperationType.QUERY})` returns `None` (valid), breaking parity with `validate(..., allowed_operation_types={OperationType.QUERY})`, which rejects the same document with `OPERATION_TYPE_FORBIDDEN`.
* **How to Fix**: Reject in `QueryValidator.verify_document()` with `ErrorCode.OPERATION_TYPE_FORBIDDEN` whenever `not doc.allowed_operation_types.issubset(effective_allowed)` (and optionally also store the exact `frozenset[OperationType]` of all operation types present in the AST on `ValidatedDocument` and enforce `present_operation_types.issubset(effective_allowed)`).
* **Tests to Add**: Add a unit test in `tests/schema_engine/test_validation_pipeline.py` validating a multi-operation query+mutation document with `allow_mutations=True` and `operation_name="SafeRead"`, then asserting `verify_document(doc, allowed_operation_types={OperationType.QUERY})` returns `CanonicalError(code=ErrorCode.OPERATION_TYPE_FORBIDDEN)`.

---

### [🔴 Blocker] CODE-003: Uncaught `ValueError` (>4300-Digit Integers) and `UnicodeEncodeError` (Lone UTF-16 Surrogates) Crash Public Entrypoints
* **Location**: `src/langchain_graphql/schema_engine/_json_guards.py:242-255` (`_estimate_scalar_json_bytes`), `src/langchain_graphql/schema_engine/validator.py:213-220` (`QueryValidator.validate`), `src/langchain_graphql/schema_engine/_ingestion.py:183,581` (`ingest_sdl_schema`, `ingest_introspection_schema`)
* **Contributing Lenses**: `general / runtime_resilience / security`
* **Verbatim Evidence**:
  ```python
  # src/langchain_graphql/schema_engine/_json_guards.py:247-255
    if isinstance(value, int):
        return len(str(value))
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return len(repr(value))
    if isinstance(value, str):
        return len(value.encode("utf-8")) + 2
  ```
* **What's Wrong**:
  1. Under Python `>=3.11` (`sys.get_int_max_str_digits() == 4300`), `len(str(value))` inside `_estimate_scalar_json_bytes()` raises an uncaught `ValueError: Exceeds the limit (4300 digits) for integer string conversion` on integers with >4,300 digits. Calling `QueryValidator.validate("query($x: Int){ping(x:$x)}", variables={"x": 10**5000})` crashes `validate()` (violating its non-throwing contract), and calling `SchemaCatalog.from_introspection({"__schema": {"x": 10**5000}})` crashes without wrapping into `SchemaEngineError` or emitting `"schema_ingestion_failed"`.
  2. Calling `.encode("utf-8")` without catching `UnicodeEncodeError` on `query` (`validator.py:216`), `sdl` (`_ingestion.py:183`), `payload` (`_ingestion.py:581`), or mapping keys/values (`_json_guards.py:254,320,433`) crashes top-level public entrypoints whenever an untrusted Python `str` contains a lone UTF-16 surrogate such as `"\ud800"`.
* **How to Fix**:
  1. Estimate integer decimal byte length in `O(1)` via `value.bit_length()` (e.g., `(1 if value < 0 else 0) + max(1, (abs(value).bit_length() * 30103) // 100000 + 1)`)—or catch `ValueError` and fail closed into `VARIABLES_LIMIT_EXCEEDED` / `VARIABLES_INVALID_STRUCTURE` / `SCHEMA_LIMIT_EXCEEDED`—and ensure Stage 10 `coerce_variable_values()` also catches `ValueError` if large integers pass Stage 1.
  2. Wrap all `.encode("utf-8")` calls on untrusted strings in `validator.py`, `_ingestion.py`, and `_json_guards.py` with `try ... except UnicodeEncodeError`, failing closed into `ValidationResult(valid=False, ...)` (`QUERY_SYNTAX_ERROR` / `VARIABLES_INVALID_STRUCTURE`) or `SchemaEngineError(SCHEMA_INGESTION_ERROR)`.
* **Tests to Add**: Add unit tests in `tests/schema_engine/test_validation_pipeline.py` and `tests/schema_engine/test_ingestion_and_snapshots.py` exercising `10**5000` in `variables` and `Mapping` introspection payloads, and lone UTF-16 surrogate strings (`"\ud800"`) in `query`, `variables`, `sdl`, and introspection `str`/`Mapping` inputs.

---

### [🔴 Blocker] CODE-004: Uncaught `TypeError` on Non-Iterable Directive `locations` in `SchemaCatalog.from_introspection()`
* **Location**: `src/langchain_graphql/schema_engine/_ingestion.py:519-530` (`_normalize_introspection_directives`)
* **Contributing Lenses**: `authenticity / general / runtime_resilience / security`
* **Verbatim Evidence**:
  ```python
        normalized_directive: dict[str, Any] = {
            "name": raw_directive["name"],
            "description": raw_directive.get("description"),
            "locations": list(raw_directive.get("locations") or ()),
            "args": [
  ```
* **What's Wrong**:
  1. `_normalize_introspection_directives()` runs outside the `try ... except (GraphQLError, TypeError, ValueError, KeyError)` handler in `ingest_introspection_schema()` and passes `raw_directive.get("locations")` directly to `list(...)` without checking its type.
  2. An untrusted JSON introspection payload such as `'{"__schema":{"types":[],"directives":[{"name":"d","locations":123,"args":[]}]}}'` (or `"locations": true`) passes `scan_json_text_limits()` and `json.loads()`, then raises an uncaught `TypeError: 'int' object is not iterable`, crashing `SchemaCatalog.from_introspection()` instead of raising `SchemaEngineError(SCHEMA_INGESTION_ERROR)` and skipping `"schema_ingestion_failed"` audit dispatch.
  3. Supplying a string such as `"locations": "FIELD"` is silently split into individual character strings `["F", "I", "E", "L", "D"]` instead of failing closed as a non-list.
* **How to Fix**: Validate `raw_locations = raw_directive.get("locations")` before converting: allow `None` (defaulting to `[]`), require `isinstance(raw_locations, list)` with every element a `str`, and raise `_ingestion_error("Introspection directive locations must be a list of strings.")` otherwise.
* **Tests to Add**: Add unit tests in `tests/schema_engine/test_ingestion_and_snapshots.py` verifying that non-iterable (`123`, `True`), string (`"FIELD"`), and non-string-element (`[123]`) directive `locations` raise `SchemaEngineError(SCHEMA_INGESTION_ERROR)` and emit the `"schema_ingestion_failed"` audit event.

---

### [🟡 Major] CODE-005: Stage 8 Schema Validation Errors Leak Policy-Denied Root Fields and Hidden `Mutation`/`Subscription` Names
* **Location**: `src/langchain_graphql/schema_engine/validator.py:496-503` (`QueryValidator.validate`)
* **Contributing Lenses**: `security`
* **Verbatim Evidence**:
  ```python
            canonical_schema_errors = tuple(
                make_canonical_error(
                    ErrorCode.QUERY_SCHEMA_VALIDATION_ERROR,
                    ErrorCategory.AGENT_CORRECTABLE,
                    error.message,
                )
                for error in schema_errors
            )
  ```
* **What's Wrong**:
  1. Stage 8 executes `graphql.validate()` against the unfiltered `internal_schema` before Stage 9 root-policy enforcement and copies `error.message` verbatim into `CanonicalError.message`.
  2. `graphql-core`'s `FieldsOnCorrectTypeRule` and `KnownTypeNamesRule` append `Did you mean '...'?` suggestions drawn from all types and fields in `internal_schema`, allowing an untrusted caller/LLM to enumerate:
     * Policy-denied root `Query` fields (`query_denylist` or outside `query_allowlist`) via near-miss typos (e.g., `query { secretAdminAudi }` -> `Did you mean 'secretAdminAudit'?`).
     * Hidden `Mutation` and `Subscription` type/field names even when `allow_mutations=False` and subscriptions are banned, via a `query` containing `... on Mutation { deleteUse }` or `... on Subscription { secretEven }`.
* **How to Fix**: Strip `Did you mean ...` suggestion suffixes from Stage 8 `QUERY_SCHEMA_VALIDATION_ERROR` messages (or filter references to hidden root types and policy-denied root fields), and reject fragment type conditions targeting `schema.subscription_type` or disabled `schema.mutation_type` prior to Stage 8.
* **Tests to Add**: Add unit tests in `tests/schema_engine/test_validation_pipeline.py` verifying that typoed queries against denied root fields and inline fragments targeting `Mutation` (when disabled) or `Subscription` do not leak hidden field or type names in `ValidationResult.errors`.

---

### [🟡 Major] CODE-006: Unhandled Pydantic `ValidationError` When Untrusted Non-String `operation_name` Fails Stage 6 with `audit_hook` Configured
* **Location**: `src/langchain_graphql/schema_engine/validator.py:372-383` (`QueryValidator.validate`), `src/langchain_graphql/schema_engine/_audit.py:48-58` (`dispatch_audit_event`)
* **Contributing Lenses**: `security`
* **Verbatim Evidence**:
  ```python
        if policy_error is not None or op_context is None:
            assert policy_error is not None
            return self._deny(
                (policy_error,),
                correlation_id=correlation_id,
                operation_name=operation_name,
                operation_type=None,
                normalized_ast=normalized_ast,
                query_fingerprint=query_fingerprint,
            )
  ```
* **What's Wrong**: `operation_name` is an untrusted external/LLM input. If a caller supplies a non-string value (e.g., `operation_name=123` or `["op"]`), Stage 6 rejects it with `OPERATION_AMBIGUOUS`, and `validator.py:377` passes the unvalidated `operation_name` into `_deny()` -> `dispatch_audit_event()`. When an `audit_hook` is configured, `AuditEvent(operation_name=operation_name, ...)` is constructed outside the hook's `try/except` block and raises an unhandled `pydantic.ValidationError`, violating `QueryValidator.validate()`'s non-throwing contract.
* **How to Fix**: Sanitize `operation_name` before passing it to `_deny()` / `AuditEvent` (`operation_name if isinstance(operation_name, str) else None`) and validate `operation_name is None or isinstance(operation_name, str)` explicitly in Stage 6.
* **Tests to Add**: Add a unit test in `tests/schema_engine/test_audit_and_isolation.py` calling `validator.validate("query Q { ping }", operation_name=123)` with an `audit_hook` configured and asserting a non-throwing `ValidationResult(valid=False)` with `OPERATION_AMBIGUOUS`.

---

### [🟡 Major] CODE-007: Narrow `RecursionError` Exception Handlers in `QueryValidator.validate()` and `SchemaCatalog._finalize_snapshot()`
* **Location**: `src/langchain_graphql/schema_engine/validator.py:242-254,464-480,548-563` (`QueryValidator.validate`), `src/langchain_graphql/schema_engine/catalog.py:199-218` (`SchemaCatalog._finalize_snapshot`)
* **Contributing Lenses**: `runtime_resilience`
* **Verbatim Evidence**:
  ```python
  # Stage 8: Bounded graphql-core schema validation.
  try:
      schema_errors = validate_graphql_document(
          internal_schema,
          document,
          max_errors=self._limits.max_validation_errors,
      )
  except RecursionError:
  ```
* **What's Wrong**: `_graphql_compat.is_recursion_or_nesting_error()` explicitly accounts for `graphql-core` 3.3.x wrapping `RecursionError` inside `TypeError` or `GraphQLError`. Unlike `_ingestion.py`, `QueryValidator.validate()` catches only `RecursionError` around `validate_graphql_document()` (Stage 8) and `coerce_variable_values()` (Stage 10), and omits `TypeError` around `parse_document()` (Stage 2). Similarly, `SchemaCatalog._finalize_snapshot()` calls `canonical_schema_sdl(schema)` without exception containment.
* **How to Fix**: Catch `(RecursionError, GraphQLError, TypeError, ValueError)` around `graphql-core` parse/validate/coercion calls in `QueryValidator.validate()` and `canonical_schema_sdl()` in `SchemaCatalog._finalize_snapshot()`, mapping `is_recursion_or_nesting_error(exc)` to depth/schema limit errors and remaining failures to redacted `ValidationResult` / `SchemaEngineError`.
* **Tests to Add**: Add unit tests simulating wrapped `TypeError`/`GraphQLError` recursion failures in `validate_graphql_document`, `parse_document`, `coerce_variable_values`, and `canonical_schema_sdl` to verify clean containment into canonical error codes.

---

### [🟡 Major] CODE-008: Fail-Open Fallback on Unrecognized `get_variable_values()` Return Shape
* **Location**: `src/langchain_graphql/schema_engine/_graphql_compat.py:155-158` (`coerce_variable_values`)
* **Contributing Lenses**: `security`
* **Verbatim Evidence**:
  ```python
    coerced_attribute = getattr(outcome, "coerced", None)
    if isinstance(coerced_attribute, dict):
        return dict(coerced_attribute), []
    return {}, []
  ```
* **What's Wrong**: If a future `graphql-core` release or unexpected runtime shape returns an object from `get_variable_values()` that is neither a `list` nor exposes a truthy `.errors` attribute nor exposes a `dict` `.coerced` attribute, `coerce_variable_values()` falls through to `return {}, []`, silently treating variable coercion as successful with empty variables rather than failing closed.
* **How to Fix**: Accept any `Mapping` for `coerced_attribute` and replace the final `return {}, []` fallback with a fail-closed error return (`return None, [GraphQLError("Unexpected variable coercion outcome from graphql-core.")]`).
* **Tests to Add**: Add a unit test verifying `coerce_variable_values()` fails closed when the underlying `get_variable_values` returns an unrecognized shape.

---

### [🟡 Major] CODE-009: Dependency Constraint `pydantic>=2.0` Permits Releases Vulnerable to `CVE-2024-3772`
* **Location**: `pyproject.toml:10-13` (`[project].dependencies`)
* **Contributing Lenses**: `security`
* **Verbatim Evidence**:
  ```toml
  dependencies = [
      "graphql-core>=3.2.14,!=3.3.0,!=3.3.1",
      "pydantic>=2.0",
  ]
  ```
* **What's Wrong**: The floor `pydantic>=2.0` permits dependency resolvers to install `pydantic` `2.0.0` through `2.3.x`, which are affected by `CVE-2024-3772` (`GHSA-mr82-8j83-vxmv`, ReDoS in email validation, fixed in `2.4.0`). While `schema_engine` does not invoke Pydantic's email validator directly, permitting vulnerable releases in package metadata exposes downstream environments.
* **How to Fix**: Tighten the dependency specifier in `pyproject.toml` to `"pydantic>=2.4.0"`.
* **Tests to Add**: Update packaging/metadata checks if applicable to assert the `pydantic>=2.4.0` minimum floor.

---

### [🟡 Major] CODE-010: Untested Error-Handling and Limit Branches in SDL File Decoding, SDL AST Bounds, and `Mapping` Introspection
* **Location**: `src/langchain_graphql/schema_engine/_ingestion.py:127-130,168-179,258-261`, `src/langchain_graphql/schema_engine/_json_guards.py:317-325,356-364,375-384` (`_validate_sdl_ast_limits`, `read_sdl_file_bounded`, `validate_introspection_mapping_limits`)
* **Contributing Lenses**: `authenticity`
* **Verbatim Evidence**:
  ```python
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _ingestion_error("GraphQL SDL file is not valid UTF-8 text.") from exc
  ```
* **What's Wrong**: Several defensive ingestion error and limit branches are not exercised by `TargetTestFiles`:
  1. `read_sdl_file_bounded()`'s `UnicodeDecodeError` handler for invalid UTF-8 SDL files.
  2. `_validate_sdl_ast_limits()`'s `DirectiveDefinitionNode` `max_args_per_field` / `max_oftype_depth` bounds and field-argument `max_oftype_depth` bound.
  3. `validate_introspection_mapping_limits()`'s rejection branches for non-string mapping keys, cyclic lists, and non-JSON-compatible scalar values (`NaN`/`±inf`/arbitrary objects) inside `Mapping` introspection payloads.
* **How to Fix**: Keep these defensive branches intact and add dedicated offline unit tests exercising each branch end-to-end through `SchemaCatalog.from_sdl()`, `from_sdl_file()`, and `from_introspection()`.
* **Tests to Add**: Add unit tests in `tests/schema_engine/test_ingestion_and_snapshots.py` covering invalid UTF-8 SDL files, SDL directive argument/depth bounds, field-argument `ofType` depth bounds, and non-string keys, cyclic lists, and `NaN`/object values inside `Mapping` introspection payloads.

---

### [🟡 Major] CODE-011: Oversized `QueryValidator.validate()` Method Exceeds Single-Screen Layout Rule
* **Location**: `src/langchain_graphql/schema_engine/validator.py:199-667` (`QueryValidator.validate`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
  def validate(
      self,
      query: str,
      *,
      variables: Mapping[str, Any] | None = None,
      operation_name: str | None = None,
  ```
* **What's Wrong**: `QueryValidator.validate()` spans 469 lines, inlining Stages 1, 2, 7, 8, and 10 directly inside one method alongside calls to Stages 3–6 and 9, violating the `DefaultRules` layout rule to keep functions short enough to read on one screen.
* **How to Fix**: Extract Stages 1, 2, 7, 8, and 10 into focused private stage helpers (mirroring `_ast_analysis.py`) so `validate()` reads cleanly on a single screen as a clear 10-stage coordinator.
* **Tests to Add**: Re-run the full validation pipeline test suite to confirm behavioral parity across all 10 stages after extraction.

---

### [🟡 Major] CODE-012: Repeated Traversal Logic and Oversized Functions in `_json_guards.py`
* **Location**: `src/langchain_graphql/schema_engine/_json_guards.py:63-521` (`scan_json_text_limits`, `validate_introspection_mapping_limits`, `validate_variables_structure_and_limits`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
  def validate_introspection_mapping_limits(
      payload: Mapping[str, Any],
      *,
      max_bytes: int,
      max_depth: int,
      max_elements: int,
  ) -> None:
  ```
* **What's Wrong**: `validate_introspection_mapping_limits()` (137 lines) and `validate_variables_structure_and_limits()` (128 lines) repeat the same ~125-line iterative DFS traversal (cycle detection via `active_path`, depth limit, string-only keys, JSON scalar validation, and UTF-8 byte estimation), differing only in `max_elements` vs. `max_collection_len` and raising `SchemaEngineError` vs. returning `CanonicalError`. Additionally, `scan_json_text_limits()` (177 lines) and both validators exceed single-screen length.
* **How to Fix**: Factor the shared iterative JSON-container traversal into one internal helper parameterized by limit bounds and error handling, and split `scan_json_text_limits()` state transitions into concise helpers.
* **Tests to Add**: Re-run ingestion and validation JSON guard tests to confirm identical limit and cycle error semantics.

---

### [🟡 Major] CODE-013: Duplicated JSON Scan/Decode Logic and Oversized Functions in `_ingestion.py`
* **Location**: `src/langchain_graphql/schema_engine/_ingestion.py:352-490,532-672` (`_normalize_introspection_type`, `ingest_introspection_schema`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
        scan_json_text_limits(
            decoded_text,
            max_depth=limits.max_json_depth,
            max_elements=limits.max_json_elements,
        )
        try:
            loaded = json.loads(decoded_text)
        except RecursionError as exc:
  ```
* **What's Wrong**: `ingest_introspection_schema()` (141 lines) duplicates the `scan_json_text_limits` + `json.loads` + exception-mapping + `isinstance(loaded, Mapping)` block across its `(bytes, bytearray)` and `str` branches. Both `ingest_introspection_schema()` and `_normalize_introspection_type()` (139 lines) also exceed single-screen length.
* **How to Fix**: Extract one bounded JSON text scan/load helper (decoding `bytes` to `str` first and sharing the `str` path—which also ensures the `CODE-001` `parse_constant` fix applies uniformly in one place) and split `_normalize_introspection_type()` by GraphQL type kind.
* **Tests to Add**: Re-run introspection ingestion tests across `bytes`, `str`, and `Mapping` inputs.

---

### [🟡 Major] CODE-014: Oversized `inspect_type()` and Repeated Byte-Budget Binary Search in `catalog.py`
* **Location**: `src/langchain_graphql/schema_engine/catalog.py:708-724,769-795,809-972` (`reduced_operation_summary`, `list_operations`, `inspect_type`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
  def inspect_type(
      self,
      type_name: str,
      *,
      field_filter: str | None = None,
  ```
* **What's Wrong**: `inspect_type()` spans 164 lines, mixing argument validation, root-type policy checks, per-kind member collection (`OBJECT`/`INTERFACE`, `INPUT_OBJECT`, `ENUM`, `UNION`, `SCALAR`), view construction, and byte-budget binary search. The prefix binary-search truncation loop (`low = 0; high = ...; while low <= high`) is also repeated across `reduced_operation_summary()`, `list_operations()`, and `inspect_type()`.
* **How to Fix**: Extract a shared prefix binary-search helper taking a view builder and byte budget, and decompose `inspect_type()` into per-kind member-collection helpers.
* **Tests to Add**: Re-run navigation and byte-budget truncation tests in `tests/schema_engine/test_navigation_and_metadata.py`.

---

### [🟡 Major] CODE-015: Public Method Doc Comments Omit Inputs and Results in `catalog.py`
* **Location**: `src/langchain_graphql/schema_engine/catalog.py:250-385,688-972` (`SchemaCatalog.from_sdl`, `from_sdl_file`, `from_introspection`, `reduced_operation_summary`, `list_operations`, `inspect_type`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
      """Ingest a GraphQL SDL string into an immutable SchemaCatalog snapshot.

      Raises:
          SchemaEngineError: On limit breach, invalid SDL/schema, or fail-closed audit failure.
      """
  ```
* **What's Wrong**: Six public methods on `SchemaCatalog` omit `Args:` and/or `Returns:` sections required by `DefaultRules` for public functions/methods (`from_sdl`, `from_sdl_file`, `from_introspection`, `reduced_operation_summary`, `list_operations`, `inspect_type`).
* **How to Fix**: Add concise `Args:` and `Returns:` sections to each public `SchemaCatalog` method docstring documenting parameter semantics and return contracts.
* **Tests to Add**: None required (documentation-only update; verify with `ruff check` and `mypy --strict`).

---

### [🟡 Major] CODE-016: Public Method Doc Comments Omit Inputs in `validator.py`
* **Location**: `src/langchain_graphql/schema_engine/validator.py:199-215,669-679` (`QueryValidator.validate`, `QueryValidator.verify_document`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
      """Run the 10-stage offline validation pipeline without raising on invalid inputs.

      Returns a frozen ``ValidationResult`` containing either an immutable
      ``ValidatedDocument`` token or canonical redacted errors.
      """
  ```
* **What's Wrong**: `QueryValidator.validate()` and `QueryValidator.verify_document()` describe their return value but omit `Args:` documenting `query`, `variables`, `operation_name`, `allowed_operation_types`, `correlation_id`, and `doc`.
* **How to Fix**: Add `Args:` sections to `validate()` and `verify_document()` documenting all parameters and boundary contracts.
* **Tests to Add**: None required (documentation-only update).

---

### [🟡 Major] CODE-017: Public Function Doc Comment Omits Inputs and Result in `errors.py`
* **Location**: `src/langchain_graphql/schema_engine/errors.py:125-142` (`make_canonical_error`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
  def make_canonical_error(
      code: str,
      category: str,
      message: str,
      *,
      details: dict[str, Any] | None = None,
  ) -> CanonicalError:
      """Build a CanonicalError with category-derived retryability."""
  ```
* **What's Wrong**: Public module function `make_canonical_error()` has only a one-line doc comment and omits `Args:` and `Returns:` descriptions required by `DefaultRules`.
* **How to Fix**: Expand the doc comment with `Args:` and `Returns:` sections describing `code`, `category`, `message`, `details`, and the resulting `CanonicalError`.
* **Tests to Add**: None required (documentation-only update).

---

### [🟡 Major] CODE-018: Public Helper Doc Comments Omit Inputs and Result in `models.py`
* **Location**: `src/langchain_graphql/schema_engine/models.py:275-307` (`build_validated_document`, `has_valid_factory_token`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
  def build_validated_document(
      *,
      normalized_ast: str,
      query_fingerprint: str,
      operation_name: str | None,
  ```
* **What's Wrong**: Public-named functions `build_validated_document()` and `has_valid_factory_token()` have only one-line doc comments, omitting `Args:` and `Returns:` sections required for public functions by `DefaultRules`.
* **How to Fix**: Document `Args:` and `Returns:` on both functions, or prefix them with `_` if they are strictly internal to `schema_engine`.
* **Tests to Add**: None required (re-run unit tests if renamed to `_`-prefixed internal helpers).

---

### [🟡 Major] CODE-019: Abbreviated Identifier Names in `_ingestion.py`
* **Location**: `src/langchain_graphql/schema_engine/_ingestion.py:218-657` (`_normalize_oftype_ref`, `_normalize_named_ref_list`, `_normalize_root_type_ref`, and local variables)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
          raw_iface_possible = raw_type.get("possibleTypes")
          if (
              isinstance(raw_iface_possible, list)
              and len(raw_iface_possible) > limits.max_fields_per_type
          ):
  ```
* **What's Wrong**: Uses abbreviated names prohibited by `DefaultRules`: `raw_iface_possible`, `_normalize_oftype_ref`, `_normalize_named_ref_list`, `normalized_refs`, `_normalize_root_type_ref`, `raw_ref`, `raw_arg`, and `exc`.
* **How to Fix**: Rename to full project vocabulary: `raw_interface_possible`, `_normalize_oftype_reference`, `_normalize_named_reference_list`, `normalized_references`, `_normalize_root_type_reference`, `raw_reference`, `raw_argument`, and `exception`.
* **Tests to Add**: Re-run ingestion tests and `mypy --strict` after renaming.

---

### [🟡 Major] CODE-020: Abbreviated Identifier Names in `catalog.py`
* **Location**: `src/langchain_graphql/schema_engine/catalog.py:280-898` (`SchemaCatalog` helpers and `inspect_type`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
          interfaces = tuple(sorted(iface.name for iface in named_type.interfaces))
          is_query_root = named_type is self._schema.query_type
          is_mutation_root = named_type is self._schema.mutation_type

          for field_name in sorted(named_type.fields.keys()):
              field_def = named_type.fields[field_name]
  ```
* **What's Wrong**: Uses abbreviated/placeholder names prohibited by `DefaultRules`: `iface`, `enum_val`, `field_def`, `arg_def`, `arg_name`, and `exc`.
* **How to Fix**: Rename to `interface`, `enum_value`, `field_definition`, `argument_definition`, `argument_name`, and `exception`.
* **Tests to Add**: Re-run navigation tests and `mypy --strict` after renaming.

---

### [🟡 Major] CODE-021: Abbreviated Identifier Names in `validator.py`
* **Location**: `src/langchain_graphql/schema_engine/validator.py:71-631` (`QueryValidator` helpers and `validate`)
* **Contributing Lenses**: `contract_readability`
* **Verbatim Evidence**:
  ```python
      resolved_op_name = op_context.resolved_operation_name
      resolved_op_type = op_context.selected_operation_type
      internal_schema = self._catalog._internal_schema()
  ```
* **What's Wrong**: Uses abbreviated names prohibited by `DefaultRules`: `var_def`, `node_var`, `exc`, `op_context`, `resolved_op_name`, `resolved_op_type`, `err`, and `validated_doc`.
* **How to Fix**: Rename to `variable_definition`, `node_variable`, `exception`, `operation_context`, `resolved_operation_name`, `resolved_operation_type`, `error`, and `validated_document`.
* **Tests to Add**: Re-run validation pipeline tests and `mypy --strict` after renaming.

---

### Minor / Nit Findings

| ID | Location | What's Wrong | How to Fix |
| :--- | :--- | :--- | :--- |
| `CODE-022` | `src/langchain_graphql/schema_engine/validator.py:91-97` (`_redact_coercion_errors`) | Fallback variable-name scan checks `sorted(type_by_name)` lexicographically, so shorter prefixes like `$a` can match `$ab` in error messages. | Sort candidate names by descending length (`(-len(name), name)`) or enforce a GraphQL name-boundary regex (`r"\$<name>(?![_A-Za-z0-9])"`). |
| `CODE-023` | `src/langchain_graphql/schema_engine/_audit.py:58-65` (`dispatch_audit_event`) | Fail-open `audit_hook` exceptions are swallowed with zero diagnostic logging, leaving operators blind to failing audit sinks. | Emit a redacted `logging.getLogger(__name__).warning(...)` (without credentials, raw variables, or raw exception strings) when `audit_hook` fails in fail-open mode. |
| `CODE-024` | `src/langchain_graphql/schema_engine/_json_guards.py:313-356`, `validator.py:215-216`, `_ingestion.py:183,581` | `validate_introspection_mapping_limits()` pushes all children before checking `max_elements`, and `query`/`sdl` call `.strip()`/`.encode("utf-8")` before checking `len(text) > max_bytes`. | Check `elements + len(node) > max_elements` before pushing children, and fast-reject `len(text) > max_bytes` before calling `.strip()` or `.encode("utf-8")`. |
| `CODE-025` | `src/langchain_graphql/schema_engine/catalog.py:759,840` (`list_operations`, `inspect_type`) | Non-string `search` or `field_filter` arguments raise raw `AttributeError` on `.lower()` instead of `SchemaEngineError(INVALID_NAVIGATION_ARGUMENT)`. | Validate `isinstance(search, str)` and `isinstance(field_filter, str)` when non-`None`, raising `_invalid_navigation_error(...)` otherwise. |
| `CODE-026` | `src/langchain_graphql/schema_engine/_ast_analysis.py:114,249,391-502,560` | `enforce_pure_ast_policy_and_disambiguation()` (112 lines) is borderline long, and the file uses abbreviated names `fragment_def` and `raw_op_type`. | Extract small operation-selection / AST-policy helpers and rename to `fragment_definition` and `raw_operation_type`. |
| `CODE-027` | `src/langchain_graphql/schema_engine/_json_guards.py:20,548` | Uses abbreviated names `_NUMBER_CONT_CHARS` and `meta`. | Rename to `_NUMBER_CONTINUATION_CHARS` and `container_metadata`. |
| `CODE-028` | `src/langchain_graphql/schema_engine/_metadata.py:93,134` | Uses abbreviated local variable name `meta`. | Rename `meta` to `container_metadata` (or `keys_or_count`). |
| `CODE-029` | `src/langchain_graphql/schema_engine/_graphql_compat.py:76` (`is_recursion_or_nesting_error`) | Uses abbreviated parameter name `exc`. | Rename parameter `exc` to `exception`. |

---

## 3. Recommended Action Plan

1. **Resolve all 4 Blockers first (`CODE-001`–`CODE-004`)**:
   * Add a fail-closed `parse_constant` rejection callback to `json.loads()` and fail closed on unknown tokens in `scan_json_text_limits()` (`CODE-001`).
   * Enforce `doc.allowed_operation_types.issubset(effective_allowed)` (and/or present AST operation types) inside `QueryValidator.verify_document()` (`CODE-002`).
   * Replace `len(str(value))` in `_estimate_scalar_json_bytes()` with `bit_length()`-based estimation (plus Stage 10 `ValueError` containment) and wrap all untrusted `.encode("utf-8")` calls to handle `UnicodeEncodeError` (`CODE-003`).
   * Validate `directives[].locations` is `None` or a `list[str]` inside `_normalize_introspection_directives()` (`CODE-004`).
2. **Fix Security, Resilience & Coverage Majors (`CODE-005`–`CODE-010`)**:
   * Strip `Did you mean ...` schema suggestions and reject fragment type conditions targeting hidden root types before Stage 8 (`CODE-005`).
   * Sanitize non-string `operation_name` before constructing `AuditEvent` (`CODE-006`).
   * Broaden `graphql-core` recursion/nesting exception containment in `QueryValidator.validate()` and `SchemaCatalog._finalize_snapshot()` (`CODE-007`).
   * Fail closed on unrecognized `get_variable_values()` return shapes (`CODE-008`), bump `pydantic>=2.4.0` in `pyproject.toml` (`CODE-009`), and add tests for the uncovered ingestion/mapping error branches (`CODE-010`).
3. **Refactor Layout, Docstrings & Naming Majors + Nits (`CODE-011`–`CODE-029`)**:
   * Split oversized functions (`QueryValidator.validate`, `_json_guards.py` DFS/scanner, `_ingestion.py` JSON loader & type normalizer, `SchemaCatalog.inspect_type` & shared binary-search truncation helper), complete public `Args:`/`Returns:` docstrings, rename abbreviated identifiers, and address the 8 Nits.
   * Re-run `pytest`, `ruff check`, `ruff format --check`, and `mypy --strict src/langchain_graphql/schema_engine`, then re-dispatch Iteration 2 of the Code Critic Swarm over the modified files.
