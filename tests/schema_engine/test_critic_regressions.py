"""Additive Step 5 regression tests for Code Critic behavioral fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graphql
import pytest

from langchain_graphql.schema_engine import (
    AuditEvent,
    ErrorCategory,
    ErrorCode,
    OperationType,
    QueryValidator,
    SchemaCatalog,
    SchemaEngineError,
    SchemaIngestionLimits,
    SchemaPolicy,
)
from langchain_graphql.schema_engine import _graphql_compat as graphql_compat
from tests.schema_engine.helpers import RICH_SCHEMA_SDL, build_introspection_payload


def _raise_wrapped_recursion(*arguments: Any, **keyword_arguments: Any) -> Any:
    """Raise a TypeError whose cause is a RecursionError to simulate graphql-core wrapping."""
    raise TypeError("wrapped recursion failure") from RecursionError(
        "maximum recursion depth exceeded"
    )


class TestIntrospectionJsonAndDirectiveHardening:
    """Verify non-standard JSON constants, malformed directives, and ingestion guards (INV-1)."""

    @pytest.mark.parametrize("constant_literal", ["NaN", "Infinity", "-Infinity"])
    @pytest.mark.parametrize("as_bytes", [False, True])
    def test_code_001_rejects_non_standard_json_constants_standalone_and_before_limits(
        self,
        constant_literal: str,
        as_bytes: bool,
    ) -> None:
        """Verify NaN/Infinity/-Infinity fail closed as SCHEMA_INGESTION_ERROR before bounds."""
        valid_json = json.dumps(
            build_introspection_payload("type Query { ping: String }")
        )
        prefix = '{"__schema": {'
        assert valid_json.startswith(prefix)
        schema_body = valid_json[len(prefix) :]
        deep_nested = '{"n":' * 25 + "1" + "}" * 25
        excess_elements = json.dumps(list(range(6_000)))
        payloads = (
            f'{prefix}"extra": {constant_literal}, {schema_body}',
            f'{prefix}"extra": {constant_literal}, "deep": {deep_nested}, {schema_body}',
            f'{prefix}"extra": {constant_literal}, "items": {excess_elements}, {schema_body}',
        )
        limits = SchemaIngestionLimits(max_json_depth=20, max_json_elements=5_000)
        for text_payload in payloads:
            raw_payload: str | bytes = (
                text_payload.encode("utf-8") if as_bytes else text_payload
            )
            with pytest.raises(SchemaEngineError) as error_capture:
                SchemaCatalog.from_introspection(raw_payload, ingestion_limits=limits)
            assert error_capture.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR
            assert error_capture.value.error.category == ErrorCategory.TERMINAL

    def test_code_001_valid_neighbor_loads_standard_introspection_str_and_bytes(
        self,
    ) -> None:
        """Verify standard JSON introspection payloads in str and bytes load cleanly."""
        encoded_text = json.dumps(
            build_introspection_payload("type Query { ping: String }")
        )
        for raw_payload in (encoded_text, encoded_text.encode("utf-8")):
            catalog = SchemaCatalog.from_introspection(raw_payload)
            assert catalog.reduced_operation_summary().total_operations == 1

    @pytest.mark.parametrize("bad_locations", [123, True, "FIELD", [123]])
    def test_code_004_rejects_malformed_directive_locations_and_emits_audit(
        self,
        bad_locations: Any,
    ) -> None:
        """Verify non-list or non-string directive locations fail closed with audit emission."""
        payload = build_introspection_payload("type Query { ping: String }")
        payload["__schema"]["directives"] = [
            {"name": "custom", "locations": bad_locations, "args": []}
        ]
        recorded_events: list[AuditEvent] = []
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_introspection(payload, audit_hook=recorded_events.append)
        assert error_capture.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR
        assert len(recorded_events) == 1
        assert recorded_events[0].event_type == "schema_ingestion_failed"

    def test_code_004_valid_neighbor_accepts_list_of_valid_directive_locations(
        self,
    ) -> None:
        """Verify directive with a valid list of string locations loads and emits schema_loaded."""
        payload = build_introspection_payload("type Query { ping: String }")
        payload["__schema"]["directives"] = [
            {"name": "custom", "locations": ["FIELD"], "args": []}
        ]
        recorded_events: list[AuditEvent] = []
        catalog = SchemaCatalog.from_introspection(
            payload, audit_hook=recorded_events.append
        )
        assert catalog.reduced_operation_summary().total_operations == 1
        assert len(recorded_events) == 1
        assert recorded_events[0].event_type == "schema_loaded"

    def test_code_010_enforces_invalid_utf8_file_directive_caps_and_mapping_shapes(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify invalid UTF-8 SDL file, directive arg/ofType limits, and bad Mappings fail."""
        bad_file = tmp_path / "invalid_utf8.graphql"
        bad_file.write_bytes(b"\xff\xfe\xfd")
        with pytest.raises(SchemaEngineError) as file_error:
            SchemaCatalog.from_sdl_file(bad_file)
        assert file_error.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR

        with pytest.raises(SchemaEngineError) as directive_args_error:
            SchemaCatalog.from_sdl(
                "directive @custom(a: String, b: String, c: String) on FIELD\n"
                "type Query { ping: String }",
                ingestion_limits=SchemaIngestionLimits(max_args_per_field=2),
            )
        assert directive_args_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        for deep_argument_sdl in (
            "type Query { ping(arg: [[[[[String]]]]]): String }",
            "directive @custom(arg: [[[[[String]]]]]) on FIELD\ntype Query { ping: String }",
        ):
            with pytest.raises(SchemaEngineError) as oftype_error:
                SchemaCatalog.from_sdl(
                    deep_argument_sdl,
                    ingestion_limits=SchemaIngestionLimits(max_oftype_depth=3),
                )
            assert oftype_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        cyclic_list: list[Any] = []
        cyclic_list.append(cyclic_list)
        for bad_mapping in (
            {"__schema": {1: "non_string_key"}},
            {"__schema": {"items": cyclic_list}},
            {"__schema": {"score": float("nan")}},
            {"__schema": {"opaque": object()}},
        ):
            with pytest.raises(SchemaEngineError) as mapping_error:
                SchemaCatalog.from_introspection(bad_mapping)
            assert mapping_error.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR

    def test_code_010_valid_neighbor_loads_utf8_file_bounded_directive_and_clean_mapping(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify valid UTF-8 SDL file, bounded directive/argument types, and clean Mapping load."""
        valid_sdl = (
            "directive @custom(first: [String!]!, second: Int) on FIELD\n"
            "type Query { ping(arg: [String!]!): String }"
        )
        valid_file = tmp_path / "valid.graphql"
        valid_file.write_text(valid_sdl, encoding="utf-8")
        limits = SchemaIngestionLimits(max_args_per_field=2, max_oftype_depth=3)

        file_catalog = SchemaCatalog.from_sdl_file(valid_file, ingestion_limits=limits)
        mapping_catalog = SchemaCatalog.from_introspection(
            build_introspection_payload(valid_sdl),
            ingestion_limits=limits,
        )
        assert file_catalog.schema_fingerprint == mapping_catalog.schema_fingerprint


class TestHugeIntegersSurrogatesAndWrappedRecursion:
    """Verify huge int/surrogate containment and wrapped recursion failures (INV-1, INV-3, INV-6)."""

    def test_code_003_contains_huge_integers_in_variables_and_introspection(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify 10**5000 never raises uncaught ValueError during validation or ingestion."""
        huge_integer = 10**5000
        validation_result = default_validator.validate(
            "query { viewer { id } }",
            variables={"count": huge_integer},
        )
        assert validation_result.valid is False
        assert validation_result.document is None
        assert validation_result.errors[0].code in {
            ErrorCode.VARIABLES_LIMIT_EXCEEDED,
            ErrorCode.VARIABLES_INVALID_STRUCTURE,
            ErrorCode.VARIABLES_COERCION_ERROR,
        }

        recorded_events: list[AuditEvent] = []
        with pytest.raises(SchemaEngineError) as ingestion_error:
            SchemaCatalog.from_introspection(
                {"__schema": {"huge": huge_integer}},
                audit_hook=recorded_events.append,
            )
        assert ingestion_error.value.error.category == ErrorCategory.TERMINAL
        assert len(recorded_events) == 1
        assert recorded_events[0].event_type == "schema_ingestion_failed"

    def test_code_003_contains_lone_utf16_surrogates_across_inputs(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify lone UTF-16 surrogates fail closed without uncaught UnicodeEncodeError."""
        surrogate = "\ud800"
        query_result = default_validator.validate(
            f'query {{ user(id: "{surrogate}") {{ id }} }}'
        )
        assert query_result.valid is False
        assert query_result.document is None

        for bad_variables in ({surrogate: "value"}, {"id": surrogate}):
            variables_result = default_validator.validate(
                "query GetUser($id: ID!) { user(id: $id) { id } }",
                variables=bad_variables,
            )
            assert variables_result.valid is False
            assert variables_result.document is None

        with pytest.raises(SchemaEngineError) as sdl_error:
            SchemaCatalog.from_sdl(f'"""{surrogate}"""\ntype Query {{ ping: String }}')
        assert sdl_error.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR

        for bad_introspection in (
            f'{{"__schema": {{"note": "{surrogate}"}}}}',
            {"__schema": {"note": surrogate}},
        ):
            with pytest.raises(SchemaEngineError) as intro_error:
                SchemaCatalog.from_introspection(bad_introspection)
            assert intro_error.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR

    def test_code_003_valid_neighbor_accepts_normal_int_and_multibyte_unicode(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify ordinary integers and valid multi-byte UTF-8 text pass ingestion and validation."""
        unicode_sdl = '"""café 🚀"""\ntype Query { user(id: ID!): String }'
        catalog = SchemaCatalog.from_sdl(unicode_sdl)
        assert catalog.reduced_operation_summary().total_operations == 1

        validation_result = default_validator.validate(
            "query Find($filter: SearchFilter) { search(filter: $filter) { __typename } }",
            variables={"filter": {"queryText": "café 🚀", "limit": 42}},
        )
        assert validation_result.valid is True
        assert validation_result.document is not None

    def test_code_007_contains_wrapped_recursion_in_parse_validate_coerce_and_canonical_sdl(
        self,
        monkeypatch: pytest.MonkeyPatch,
        default_validator: QueryValidator,
    ) -> None:
        """Verify wrapped TypeError(from RecursionError) is contained across all shim calls."""
        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(graphql, "parse", _raise_wrapped_recursion)
            parse_result = default_validator.validate("query { viewer { id } }")
            assert parse_result.valid is False
            assert parse_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(graphql, "validate", _raise_wrapped_recursion)
            validate_result = default_validator.validate("query { viewer { id } }")
            assert validate_result.valid is False
            assert (
                validate_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED
            )

        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(
                graphql_compat, "get_variable_values", _raise_wrapped_recursion
            )
            coerce_result = default_validator.validate(
                "query GetUser($id: ID!) { user(id: $id) { id } }",
                variables={"id": "user-1"},
            )
            assert coerce_result.valid is False
            assert coerce_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(
                graphql_compat, "print_schema", _raise_wrapped_recursion
            )
            with pytest.raises(SchemaEngineError) as canonical_error:
                SchemaCatalog.from_sdl("type Query { ping: String }")
            assert canonical_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        healthy_result = default_validator.validate(
            "query GetUser($id: ID!) { user(id: $id) { id } }",
            variables={"id": "user-1"},
        )
        assert healthy_result.valid is True


class TestPolicyVerificationSuggestionsAndVariablesRegressions:
    """Verify verify_document, suggestion redaction, operation_name, coercion, and navigation (INV-4, INV-5, INV-6, INV-9, G-2, G-6)."""

    def test_code_002_verify_document_rejects_multi_operation_document_with_disallowed_sibling(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify verify_document rejects a token whose AST embeds a disallowed mutation sibling."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(allow_mutations=True)
        )
        validator = QueryValidator(catalog)
        mixed_result = validator.validate(
            'query SafeRead { viewer { id } } mutation DangerousWrite { deleteUser(id: "1") }',
            operation_name="SafeRead",
            allowed_operation_types=None,
        )
        assert mixed_result.valid is True
        assert mixed_result.document is not None

        mismatch = validator.verify_document(
            mixed_result.document,
            allowed_operation_types={OperationType.QUERY},
        )
        assert mismatch is not None
        assert mismatch.code == ErrorCode.OPERATION_TYPE_FORBIDDEN
        assert mismatch.category == ErrorCategory.TERMINAL

        query_only_result = validator.validate(
            "query SafeRead { viewer { id } }",
            operation_name="SafeRead",
            allowed_operation_types={OperationType.QUERY},
        )
        assert query_only_result.valid is True
        assert query_only_result.document is not None
        assert (
            validator.verify_document(
                query_only_result.document,
                allowed_operation_types={OperationType.QUERY},
            )
            is None
        )

    @pytest.mark.parametrize(
        ("typo_query", "forbidden_tokens"),
        [
            ("query { secretRepor }", ("secretReport", "Did you mean")),
            (
                "query { ... on Mutation { deleteUse } }",
                ("deleteUser", "Did you mean"),
            ),
            (
                "query { ... on Subscription { userUpdate } }",
                ("userUpdated", "Did you mean"),
            ),
        ],
    )
    def test_code_005_validation_errors_never_leak_denied_or_disabled_suggestions(
        self,
        rich_sdl: str,
        typo_query: str,
        forbidden_tokens: tuple[str, ...],
    ) -> None:
        """Verify typoed queries never disclose denied or disabled fields via Did-you-mean hints."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                query_denylist=frozenset({"secretReport"}),
                allow_mutations=False,
            ),
        )
        validator = QueryValidator(catalog)
        denied_result = validator.validate(typo_query)
        assert denied_result.valid is False
        combined_messages = " ".join(error.message for error in denied_result.errors)
        for token in forbidden_tokens:
            assert token not in combined_messages

        permitted_result = validator.validate("query { viewer { id } }")
        assert permitted_result.valid is True

    def test_code_006_non_string_operation_name_fails_closed_with_null_audit_name(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify non-string operation_name returns OPERATION_AMBIGUOUS and audits operation_name=None."""
        recorded_events: list[AuditEvent] = []
        validator = QueryValidator(default_catalog, audit_hook=recorded_events.append)

        bad_result = validator.validate(
            "query FetchViewer { viewer { id } }",
            operation_name=123,  # type: ignore[arg-type]
        )
        assert bad_result.valid is False
        assert bad_result.document is None
        assert bad_result.errors[0].code == ErrorCode.OPERATION_AMBIGUOUS
        assert len(recorded_events) == 1
        assert recorded_events[0].event_type == "validation_denied"
        assert recorded_events[0].operation_name is None

        valid_result = validator.validate(
            "query FetchViewer { viewer { id } }",
            operation_name="FetchViewer",
        )
        assert valid_result.valid is True
        assert len(recorded_events) == 2
        assert recorded_events[1].event_type == "validation_passed"
        assert recorded_events[1].operation_name == "FetchViewer"

    def test_code_008_unrecognized_get_variable_values_return_fails_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        default_validator: QueryValidator,
    ) -> None:
        """Verify unrecognized get_variable_values return fails closed instead of returning empty dict."""
        schema = graphql.build_schema(RICH_SCHEMA_SDL)
        parsed = graphql.parse("query GetUser($id: ID!) { user(id: $id) { id } }")
        operation_definition = parsed.definitions[0]
        assert isinstance(operation_definition, graphql.OperationDefinitionNode)

        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(
                graphql_compat,
                "get_variable_values",
                lambda *arguments, **keyword_arguments: object(),
            )
            coerced, errors = graphql_compat.coerce_variable_values(
                schema,
                operation_definition.variable_definitions,
                {"id": "user-1"},
            )
            assert coerced is None
            assert len(errors) >= 1

            validation_result = default_validator.validate(
                "query GetUser($id: ID!) { user(id: $id) { id } }",
                variables={"id": "user-1"},
            )
            assert validation_result.valid is False
            assert (
                validation_result.errors[0].code == ErrorCode.VARIABLES_COERCION_ERROR
            )

        normal_result = default_validator.validate(
            "query GetUser($id: ID!) { user(id: $id) { id } }",
            variables={"id": "user-1"},
        )
        assert normal_result.valid is True
        assert normal_result.document is not None
        assert normal_result.document.coerced_variables["id"] == "user-1"

    def test_code_022_prefix_overlapping_variable_name_reports_exact_failing_variable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify failing variable $ab reports ab/SearchFilter rather than prefix $a/Int."""
        sdl_text = (
            "input SearchFilter { queryText: String }\n"
            "type Query { run(a: Int!, ab: SearchFilter!): String }"
        )
        validator = QueryValidator(SchemaCatalog.from_sdl(sdl_text))
        query_text = "query Run($a: Int!, $ab: SearchFilter!) { run(a: $a, ab: $ab) }"

        failed_result = validator.validate(
            query_text,
            variables={"a": 1, "ab": "bad_secret_value"},
        )
        assert failed_result.valid is False
        error = failed_result.errors[0]
        assert error.code == ErrorCode.VARIABLES_COERCION_ERROR
        rendered = f"{error.message} {error.details}"
        assert "bad_secret_value" not in rendered
        assert "ab" in rendered
        assert "SearchFilter" in rendered
        assert error.details.get("variable") != "a"
        assert "Int" not in rendered

        with monkeypatch.context() as patch_scope:
            patch_scope.setattr(
                graphql_compat,
                "get_variable_values",
                lambda *arguments, **keyword_arguments: [
                    graphql.GraphQLError(
                        "Variable '$ab' got invalid value 'bad_secret_value'; "
                        "Expected type 'SearchFilter!'."
                    )
                ],
            )
            nodeless_result = validator.validate(
                query_text,
                variables={"a": 1, "ab": "bad_secret_value"},
            )
            assert nodeless_result.valid is False
            nodeless_error = nodeless_result.errors[0]
            assert nodeless_error.code == ErrorCode.VARIABLES_COERCION_ERROR
            nodeless_rendered = f"{nodeless_error.message} {nodeless_error.details}"
            assert "bad_secret_value" not in nodeless_rendered
            assert nodeless_error.details.get("variable") == "ab"
            assert "SearchFilter" in nodeless_rendered
            assert "Int" not in nodeless_rendered

        valid_result = validator.validate(
            query_text,
            variables={"a": 1, "ab": {"queryText": "ok"}},
        )
        assert valid_result.valid is True

    def test_code_025_non_string_navigation_filters_raise_invalid_navigation_argument(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify non-string search and field_filter raise INVALID_NAVIGATION_ARGUMENT."""
        with pytest.raises(SchemaEngineError) as search_error:
            default_catalog.list_operations(search=123)  # type: ignore[arg-type]
        assert search_error.value.error.code == ErrorCode.INVALID_NAVIGATION_ARGUMENT
        assert search_error.value.error.category == ErrorCategory.AGENT_CORRECTABLE

        with pytest.raises(SchemaEngineError) as filter_error:
            default_catalog.inspect_type("User", field_filter=123)  # type: ignore[arg-type]
        assert filter_error.value.error.code == ErrorCode.INVALID_NAVIGATION_ARGUMENT
        assert filter_error.value.error.category == ErrorCategory.AGENT_CORRECTABLE

        valid_list = default_catalog.list_operations(search="view")
        assert [item.name for item in valid_list.items] == ["viewer"]
        valid_inspection = default_catalog.inspect_type("User", field_filter="id")
        assert [field.name for field in valid_inspection.fields] == ["id"]
