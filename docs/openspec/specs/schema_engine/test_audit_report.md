---
sdd_report_id: TAR-schema_engine
sdd_subsystem_id: schema_engine
test_audit_verdict: APPROVED
---

# Test Audit Report: `schema_engine` (Iteration 3)

## Audit Summary
* **Subsystem**: `schema_engine` (`docs/openspec/specs/schema_engine/design.md`)
* **Iteration**: `3` (Delta-scoped re-audit of 4 modified test files; 5 unchanged test/supporting files carried forward cleanly)
* **Verdict**: `APPROVED` (`0` Blockers, `2` Majors, `3` Nits)
* **Dispatched Auditors**: `sdd_egm_code_auditor_test_rigor`, `sdd_egm_code_auditor_test_fidelity` (`🟢 PASS`), `sdd_egm_code_auditor_test_maintainability`
* **Pruned / Carryover Tiers**:
  * `sdd_egm_code_auditor_eval_rigor`: 🟢 FAST_PASS: No eval files to audit
  * Unchanged test and supporting files (`tests/__init__.py`, `tests/schema_engine/__init__.py`, `tests/schema_engine/helpers.py`, `tests/schema_engine/conftest.py`, `tests/schema_engine/test_audit_and_isolation.py`): 🟢 FAST_PASS (Carryover): Unchanged files carried forward from prior pass with zero findings
* **Iteration 2 Remediation Status**: All four Iteration 2 Blockers (`TEST-001` Python 3.11+ `Protocol` check, `TEST-002` Stage 8 `len(result.errors) in {2, 3}` abort-sentinel tolerance, `TEST-003` unmasked `max_json_depth` / `max_oftype_depth` bounds, `TEST-004` isolated Stage 2 `max_query_comments` and 3-vs-4 boundary controls) and Iteration 2 Majors (`TEST-005` positive signature/compound-leaf/arg-cap checks, `TEST-006` omitted `variables=None` and `INV-6` cross-stage ordering, `TEST-007` omitted `CatalogViewLimits` defaults, `TEST-008` split single-behavior methods in `test_validation_pipeline.py`) are verified remediated with zero fidelity regressions across `Python >= 3.11` and `graphql-core` `3.2.14` / `3.3.2+`. Two non-blocking `🟡 Major` rigor tightenings and three `🟢 Nit` maintainability items remain below.

## Summary Index

| ID | Severity | Auditor(s) | Location | One-Line Summary |
| :--- | :--- | :--- | :--- | :--- |
| `TEST-001` | 🟡 Major | `test_rigor` | `tests/schema_engine/test_navigation_and_metadata.py:577-582` | metadata_policy="sanitize" signature check allows uncapped defaults or silent omission |
| `TEST-002` | 🟡 Major | `test_rigor` | `tests/schema_engine/test_validation_pipeline.py:221-235` | max_variables_bytes=64 masks Stage 1 max_variables_depth=4 for nested dictionaries |
| `TEST-003` | 🟢 Nit | `test_maintainability` | `tests/schema_engine/test_navigation_and_metadata.py:464-488` | Minor abbreviation in arg_cap and arg_capped_catalog variable names |
| `TEST-004` | 🟢 Nit | `test_maintainability` | `tests/schema_engine/test_validation_pipeline.py:232-292, 366-435` | Borderline multi-behavior Stage 2 and Stage 5 test methods |
| `TEST-005` | 🟢 Nit | `test_maintainability` | `tests/schema_engine/test_ingestion_and_snapshots.py:491-552` | Borderline multi-cap introspection test method bundles four caps |

---

## Major Findings

### [🟡 Major] TEST-001: `metadata_policy="sanitize"` Check on `OperationSignature.signature` Allows Uncapped Defaults or Silent Omission
* **Location**: `tests/schema_engine/test_navigation_and_metadata.py:577-582` (`TestDeprecationAndMetadataPolicies.test_metadata_policy_sanitize_strips_control_chars_and_caps_all_metadata_strings`)
* **Auditor(s)**: `sdd_egm_code_auditor_test_rigor`
* **Verbatim Evidence**:
  ```python
            assert "filter" in operations_by_name["search"].signature
            assert all(
                control not in operations_by_name["search"].signature
                for control in CONTROL_CHARACTERS
            )
  ```
* **What's Wrong**:
  1. In `RICH_SCHEMA_SDL`, `Query.search`'s `filter` argument default contains `queryText: "raw_filter_default\u0007\nDELIMITER"` (29 characters, exceeding `max_metadata_chars=24`). Under `metadata_policy="sanitize"`, `design.md` (Section 2.2, Section 2.3, `INV-7`) requires argument `defaultValue` inside `OperationSignature.signature` to be sanitized and capped to `max_metadata_chars` rather than left uncapped or silently dropped.
  2. Lines 577–582 only assert that `"search"` and `"filter"` appear and that no control characters remain, allowing two defective implementations to pass: a formatter that strips control characters without capping at `max_metadata_chars=24` (leaking the `"DELIMITER"` tail), or a formatter that silently omits `defaultValue` in `"sanitize"` mode (behaving like `"omit"`).
* **How to Fix**:
  1. Assert both that `operations_by_name["search"].signature` retains sanitized default-value rendering (e.g., `"=" in operations_by_name["search"].signature`) and that the uncapped tail is truncated (`"DELIMITER" not in operations_by_name["search"].signature`), which holds whether the implementation caps individual default string leaves or the full rendered default literal to `max_metadata_chars=24`.

### [🟡 Major] TEST-002: `max_variables_bytes=64` Masks `max_variables_depth=4` for Nested Dictionaries in Stage 1
* **Location**: `tests/schema_engine/test_validation_pipeline.py:221-235` (`TestValidatorConstructionAndPreParseStage.test_stage_1_enforces_variables_depth_collection_and_byte_limits`)
* **Auditor(s)**: `sdd_egm_code_auditor_test_rigor`
* **Verbatim Evidence**:
  ```python
                max_variables_bytes=64,
            ),
        )
        for oversized_variables in (
            _build_deep_nested_dict(1200),
  ```
* **What's Wrong**:
  1. All five oversized `variables` inputs share a single `QueryValidator` configured with `max_variables_depth=4`, `max_variables_collection_len=5`, and `max_variables_bytes=64`, and all three limits emit the same error code (`ErrorCode.VARIABLES_LIMIT_EXCEEDED`).
  2. While `{"nested": _build_deep_nested_list(10)}` is ~39 bytes (`<= 64`) and tests list depth in isolation, `_build_deep_nested_dict(1200)` is ~12,016 bytes (`>> 64`). A defective implementation that omits `max_variables_depth` enforcement on `Mapping` objects—or uses a recursive walker that aborts around depth 7 when the 64-byte cap trips—still returns `VARIABLES_LIMIT_EXCEEDED` without ever testing dictionary depth limits or deep iterative traversal.
* **How to Fix**:
  1. Isolate Stage 1 `variables` depth checks under a dedicated `QueryValidator` with generous `max_variables_bytes` (e.g., `65_536`) and `max_variables_collection_len` (e.g., `500`), testing exact boundary and overflow cases:

     | Input (`max_variables_depth=4`, `max_variables_bytes=65_536`) | Expected Result |
     | :--- | :--- |
     | `_build_deep_nested_dict(4)` (exact boundary) | Accepted past Stage 1 (no `VARIABLES_LIMIT_EXCEEDED`) |
     | `_build_deep_nested_dict(5)` (moderate depth, well below 64 KB and recursion limit) | Rejected with `ErrorCode.VARIABLES_LIMIT_EXCEEDED` |
     | `_build_deep_nested_dict(1200)` (extreme depth, iterative non-crashing) | Rejected with `ErrorCode.VARIABLES_LIMIT_EXCEEDED` |

---

### Minor / Nit Findings

| ID | Location | What's Wrong | How to Fix |
| :--- | :--- | :--- | :--- |
| `TEST-003` | `tests/schema_engine/test_navigation_and_metadata.py:464-488` | `arg_cap` and `arg_capped_catalog` abbreviate `argument` as singular `arg` (unlike design's plural `args` or spelled-out `argument` elsewhere in the file). | Rename `arg_cap` to `argument_cap` and `arg_capped_catalog` to `argument_capped_catalog` (or `args_capped_catalog`). |
| `TEST-004` | `tests/schema_engine/test_validation_pipeline.py:232-292, 366-435` | `test_stage_5_saturating_dag_dp_blocks_diamond_blowup_fragment_aliases_and_unused_bloat` (70 lines) bundles selection-complexity and alias caps, and `test_stage_2_rejects_syntax_token_comment_and_recursion_failures` (61 lines) bundles syntax, token, comment, and recursion checks. | Optionally split Stage 5 complexity vs. alias bounds and Stage 2 syntax/token vs. comment-boundary vs. parser-recursion checks into shorter single-screen methods. |
| `TEST-005` | `tests/schema_engine/test_ingestion_and_snapshots.py:491-552` | `test_from_introspection_enforces_oftype_and_schema_shape_caps` (62 lines) runs four distinct introspection shape caps sequentially in one method. | Optionally separate `max_oftype_depth` boundary/recursion checks from a `@pytest.mark.parametrize` table covering `max_args_per_field`, `max_types`, and `max_fields_per_type`. |
