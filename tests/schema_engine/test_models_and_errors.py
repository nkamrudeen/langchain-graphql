"""Unit tests for schema_engine models, policy/limit validation, and error taxonomy."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from typing import Any, Protocol

import pytest
from pydantic import ValidationError

from langchain_graphql.schema_engine import (
    ArgumentView,
    AuditEvent,
    CanonicalError,
    CatalogViewLimits,
    CostEstimator,
    EnumValueView,
    ErrorCategory,
    ErrorCode,
    FieldView,
    InputFieldView,
    OperationListPage,
    OperationSignature,
    OperationSummaryView,
    OperationType,
    SchemaEngineError,
    SchemaIngestionLimits,
    SchemaPolicy,
    SourceKind,
    TypeInspectionView,
    ValidationLimits,
)

REQUIRED_ERROR_CODE_NAMES: tuple[str, ...] = (
    "SCHEMA_INGESTION_ERROR",
    "SCHEMA_LIMIT_EXCEEDED",
    "SCHEMA_TYPE_NOT_FOUND",
    "INVALID_NAVIGATION_ARGUMENT",
    "QUERY_LIMIT_EXCEEDED",
    "QUERY_SYNTAX_ERROR",
    "QUERY_TOKEN_LIMIT_EXCEEDED",
    "QUERY_FRAGMENT_ERROR",
    "QUERY_FRAGMENT_CYCLE",
    "QUERY_DEPTH_LIMIT_EXCEEDED",
    "QUERY_COMPLEXITY_LIMIT_EXCEEDED",
    "QUERY_ALIAS_LIMIT_EXCEEDED",
    "QUERY_COST_LIMIT_EXCEEDED",
    "COST_ESTIMATOR_FAILURE",
    "QUERY_SCHEMA_VALIDATION_ERROR",
    "OPERATION_AMBIGUOUS",
    "MUTATION_DISABLED",
    "OPERATION_TYPE_FORBIDDEN",
    "INTROSPECTION_FORBIDDEN",
    "OPERATION_POLICY_DENIED",
    "VARIABLES_INVALID_STRUCTURE",
    "VARIABLES_LIMIT_EXCEEDED",
    "VARIABLES_UNDECLARED_KEY",
    "VARIABLES_COERCION_ERROR",
    "AUDIT_HOOK_FAILURE",
    "VALIDATED_DOCUMENT_MISMATCH",
    "TRANSPORT_ERROR",
    "TRANSPORT_TIMEOUT",
    "TRANSPORT_RATE_LIMITED",
    "RESPONSE_TRUNCATED",
    "RESPONSE_INVALID_JSON",
    "AUTH_PROVIDER_ERROR",
    "MUTATION_APPROVAL_REJECTED",
    "MUTATION_APPROVAL_ERROR",
    "MUTATION_OUTCOME_AMBIGUOUS",
    "AGENT_BUDGET_EXHAUSTED",
)


class TestEnumsAndTaxonomy:
    """Verify OperationType, SourceKind, ErrorCategory, ErrorCode, and CanonicalError (G-6)."""

    def test_operation_type_exposes_query_and_mutation_only(self) -> None:
        """Verify OperationType is a string enum restricted to query and mutation."""
        assert OperationType.QUERY == "query"
        assert OperationType.MUTATION == "mutation"
        assert isinstance(OperationType.QUERY, str)
        assert set(OperationType) == {OperationType.QUERY, OperationType.MUTATION}
        assert not hasattr(OperationType, "SUBSCRIPTION")

    def test_source_kind_exposes_canonical_constructor_constants(self) -> None:
        """Verify SourceKind exposes sdl, sdl_file, and introspection string values."""
        assert SourceKind.SDL == "sdl"
        assert SourceKind.SDL_FILE == "sdl_file"
        assert SourceKind.INTROSPECTION == "introspection"

    def test_error_category_constants_match_contract(self) -> None:
        """Verify ErrorCategory defines all four canonical category strings."""
        assert ErrorCategory.TERMINAL == "terminal"
        assert ErrorCategory.AGENT_CORRECTABLE == "agent_correctable"
        assert ErrorCategory.TRANSPORT_RETRYABLE == "transport_retryable"
        assert ErrorCategory.UNKNOWN == "unknown"

    def test_error_code_defines_all_distinct_string_constants(self) -> None:
        """Verify ErrorCode defines every core and reserved downstream code uniquely."""
        resolved_codes = [
            getattr(ErrorCode, name) for name in REQUIRED_ERROR_CODE_NAMES
        ]
        assert all(isinstance(code, str) and len(code) > 0 for code in resolved_codes)
        assert len(set(resolved_codes)) == len(REQUIRED_ERROR_CODE_NAMES)

    @pytest.mark.parametrize(
        ("category_name", "expected_retryable"),
        [
            ("TRANSPORT_RETRYABLE", True),
            ("TERMINAL", False),
            ("AGENT_CORRECTABLE", False),
            ("UNKNOWN", False),
        ],
    )
    def test_canonical_error_retryable_follows_category_invariant(
        self,
        category_name: str,
        expected_retryable: bool,
    ) -> None:
        """Verify CanonicalError.retryable is True strictly for transport_retryable."""
        category = getattr(ErrorCategory, category_name)
        error = CanonicalError(
            code=ErrorCode.TRANSPORT_ERROR,
            category=category,
            message="Structured failure.",
            retryable=not expected_retryable,
        )
        assert error.retryable is expected_retryable
        assert error.schema_version == "1"
        assert error.details == {}

    def test_canonical_error_falls_back_to_unknown_for_unrecognized_category(
        self,
    ) -> None:
        """Verify unknown future categories and codes deserialize safely with retryable=False."""
        deserialized = CanonicalError.model_validate(
            {
                "code": "FUTURE_DOWNSTREAM_CODE_V2",
                "category": "future_unrecognized_category",
                "message": "Forward-compatible error payload.",
                "retryable": True,
                "future_extra_field": "ignored",
            }
        )
        assert deserialized.code == "FUTURE_DOWNSTREAM_CODE_V2"
        assert deserialized.category == ErrorCategory.UNKNOWN
        assert deserialized.retryable is False
        assert not hasattr(deserialized, "future_extra_field")

    def test_canonical_error_is_frozen(self) -> None:
        """Verify CanonicalError instances cannot be mutated after construction."""
        error = CanonicalError(
            code=ErrorCode.QUERY_SYNTAX_ERROR,
            category=ErrorCategory.AGENT_CORRECTABLE,
            message="Syntax error.",
        )
        with pytest.raises(ValidationError):
            error.message = "mutated"  # type: ignore[misc]

    def test_schema_engine_error_wraps_canonical_error(self) -> None:
        """Verify SchemaEngineError inherits Exception and exposes the wrapped CanonicalError."""
        canonical = CanonicalError(
            code=ErrorCode.SCHEMA_INGESTION_ERROR,
            category=ErrorCategory.TERMINAL,
            message="Schema could not be parsed.",
        )
        raised_error = SchemaEngineError(canonical)
        assert isinstance(raised_error, Exception)
        assert raised_error.error == canonical

    def test_cost_estimator_protocol_supports_structural_typing(self) -> None:
        """Verify CostEstimator is a typing Protocol with the exact callable signature."""
        assert Protocol in CostEstimator.__mro__
        assert "__call__" in CostEstimator.__dict__
        signature = inspect.signature(CostEstimator.__call__)
        parameter_names = list(signature.parameters.keys())
        assert parameter_names == [
            "self",
            "document",
            "schema",
            "variables",
            "operation_name",
        ]
        assert signature.parameters["operation_name"].default is None


class TestPolicyAndLimitValidation:
    """Verify strict fail-closed validation on SchemaPolicy and limit models (G-6)."""

    def test_schema_ingestion_limits_defaults_match_specification(self) -> None:
        """Verify SchemaIngestionLimits default values match Section 2.3."""
        limits = SchemaIngestionLimits()
        assert limits.max_schema_bytes == 10_485_760
        assert limits.max_schema_tokens == 250_000
        assert limits.max_schema_comments == 50_000
        assert limits.max_types == 10_000
        assert limits.max_fields_per_type == 2_000
        assert limits.max_args_per_field == 256
        assert limits.max_json_depth == 64
        assert limits.max_json_elements == 500_000
        assert limits.max_oftype_depth == 16

    def test_validation_limits_defaults_match_specification(self) -> None:
        """Verify ValidationLimits default values match Section 2.3."""
        limits = ValidationLimits()
        assert limits.max_query_bytes == 32_768
        assert limits.max_query_tokens == 4_096
        assert limits.max_query_comments == 256
        assert limits.max_validation_errors == 20
        assert limits.max_depth == 10
        assert limits.max_expanded_selections == 200
        assert limits.max_aliases == 32
        assert limits.max_query_cost is None
        assert limits.max_variables_bytes == 65_536
        assert limits.max_variables_depth == 16
        assert limits.max_variables_collection_len == 500

    def test_catalog_view_limits_defaults_match_specification(self) -> None:
        """Verify CatalogViewLimits default values match Section 2.3."""
        limits = CatalogViewLimits()
        assert limits.summary_max_bytes == 8_192
        assert limits.max_page_bytes == 16_384
        assert limits.default_page_limit == 50
        assert limits.max_page_limit == 200
        assert limits.max_args_per_field == 64
        assert limits.max_metadata_chars == 256

    def test_schema_policy_defaults_are_fail_closed(self) -> None:
        """Verify SchemaPolicy defaults disable mutations, introspection, and raw metadata."""
        policy = SchemaPolicy()
        assert policy.allow_mutations is False
        assert policy.allow_introspection_fields is False
        assert policy.query_allowlist is None
        assert policy.query_denylist == frozenset()
        assert policy.mutation_allowlist is None
        assert policy.mutation_denylist == frozenset()
        assert policy.deprecation_policy == "include"
        assert policy.metadata_policy == "omit"

    @pytest.mark.parametrize(
        ("model_class", "typo_fields"),
        [
            (SchemaPolicy, {"allow_mutation": True}),
            (SchemaIngestionLimits, {"max_schema_byte": 1024}),
            (ValidationLimits, {"max_depths": 5}),
            (CatalogViewLimits, {"summary_max_byte": 1024}),
        ],
    )
    def test_config_models_forbid_extra_fields(
        self,
        model_class: type[Any],
        typo_fields: dict[str, Any],
    ) -> None:
        """Verify policy and limit models reject unknown typoed fields via extra='forbid'."""
        with pytest.raises(ValidationError):
            model_class(**typo_fields)

    @pytest.mark.parametrize(
        ("model_class", "field_name"),
        [
            (SchemaIngestionLimits, "max_schema_bytes"),
            (SchemaIngestionLimits, "max_schema_tokens"),
            (SchemaIngestionLimits, "max_schema_comments"),
            (SchemaIngestionLimits, "max_types"),
            (SchemaIngestionLimits, "max_fields_per_type"),
            (SchemaIngestionLimits, "max_args_per_field"),
            (SchemaIngestionLimits, "max_json_depth"),
            (SchemaIngestionLimits, "max_json_elements"),
            (SchemaIngestionLimits, "max_oftype_depth"),
            (ValidationLimits, "max_query_bytes"),
            (ValidationLimits, "max_query_tokens"),
            (ValidationLimits, "max_query_comments"),
            (ValidationLimits, "max_validation_errors"),
            (ValidationLimits, "max_depth"),
            (ValidationLimits, "max_expanded_selections"),
            (ValidationLimits, "max_aliases"),
            (ValidationLimits, "max_query_cost"),
            (ValidationLimits, "max_variables_bytes"),
            (ValidationLimits, "max_variables_depth"),
            (ValidationLimits, "max_variables_collection_len"),
            (CatalogViewLimits, "summary_max_bytes"),
            (CatalogViewLimits, "max_page_bytes"),
            (CatalogViewLimits, "default_page_limit"),
            (CatalogViewLimits, "max_page_limit"),
            (CatalogViewLimits, "max_args_per_field"),
            (CatalogViewLimits, "max_metadata_chars"),
        ],
    )
    def test_numeric_cap_fields_reject_non_positive_or_non_strict_int_values(
        self,
        model_class: type[Any],
        field_name: str,
    ) -> None:
        """Verify all 26 numeric cap fields enforce strict positive finite integers (>= 1)."""
        for invalid_value in (0, -1, True, False, 1.5, float("inf"), float("nan")):
            with pytest.raises(ValidationError):
                model_class(**{field_name: invalid_value})

    @pytest.mark.parametrize(
        ("field_name", "invalid_value"),
        [
            ("deprecation_policy", "drop"),
            ("metadata_policy", "escape"),
        ],
    )
    def test_schema_policy_rejects_unrecognized_policy_literals(
        self,
        field_name: str,
        invalid_value: str,
    ) -> None:
        """Verify SchemaPolicy fails closed on unrecognized deprecation or metadata modes."""
        with pytest.raises(ValidationError):
            SchemaPolicy(**{field_name: invalid_value})

    @pytest.mark.parametrize(
        ("model_class", "field_name", "replacement_value"),
        [
            (SchemaPolicy, "allow_mutations", True),
            (SchemaIngestionLimits, "max_types", 50),
            (ValidationLimits, "max_depth", 5),
            (CatalogViewLimits, "summary_max_bytes", 1024),
        ],
    )
    def test_config_models_are_frozen(
        self,
        model_class: type[Any],
        field_name: str,
        replacement_value: Any,
    ) -> None:
        """Verify all four policy and limit models reject attribute mutation after construction."""
        instance = model_class()
        with pytest.raises(ValidationError):
            setattr(instance, field_name, replacement_value)


class TestAdditiveViewAndAuditModels:
    """Verify wire, view, and AuditEvent models allow additive fields and stay frozen (G-6)."""

    @pytest.mark.parametrize(
        ("model_class", "payload"),
        [
            (
                OperationSignature,
                {
                    "name": "viewer",
                    "operation_type": "query",
                    "signature": "viewer: User",
                    "return_type": "User",
                    "is_deprecated": False,
                    "future_field": "ignored",
                },
            ),
            (
                OperationSummaryView,
                {
                    "schema_fingerprint": "a" * 64,
                    "schema_version": "1.0",
                    "operations": (),
                    "total_operations": 0,
                    "truncated": False,
                    "byte_length": 120,
                    "future_field": "ignored",
                },
            ),
            (
                OperationListPage,
                {
                    "schema_fingerprint": "a" * 64,
                    "items": (),
                    "total": 0,
                    "offset": 0,
                    "limit": 50,
                    "has_more": False,
                    "future_field": "ignored",
                },
            ),
            (
                ArgumentView,
                {
                    "name": "id",
                    "type_repr": "ID!",
                    "has_default": False,
                    "default_value": None,
                    "is_deprecated": False,
                    "deprecation_reason": None,
                    "description": None,
                    "future_field": "ignored",
                },
            ),
            (
                FieldView,
                {
                    "name": "viewer",
                    "type_repr": "User",
                    "args": (),
                    "is_deprecated": False,
                    "deprecation_reason": None,
                    "description": None,
                    "future_field": "ignored",
                },
            ),
            (
                InputFieldView,
                {
                    "name": "limit",
                    "type_repr": "Int",
                    "has_default": True,
                    "default_value": None,
                    "is_deprecated": False,
                    "deprecation_reason": None,
                    "description": None,
                    "future_field": "ignored",
                },
            ),
            (
                EnumValueView,
                {
                    "name": "MEMBER",
                    "is_deprecated": False,
                    "deprecation_reason": None,
                    "description": None,
                    "future_field": "ignored",
                },
            ),
            (
                TypeInspectionView,
                {
                    "schema_fingerprint": "a" * 64,
                    "name": "DateTime",
                    "kind": "SCALAR",
                    "description": None,
                    "fields": (),
                    "input_fields": (),
                    "enum_values": (),
                    "interfaces": (),
                    "possible_types": (),
                    "total_members": 0,
                    "offset": 0,
                    "limit": 50,
                    "has_more": False,
                    "future_field": "ignored",
                },
            ),
            (
                AuditEvent,
                {
                    "event_type": "schema_loaded",
                    "correlation_id": "corr-1",
                    "schema_fingerprint": "a" * 64,
                    "operation_name": None,
                    "operation_type": None,
                    "query_fingerprint": None,
                    "error_codes": (),
                    "details": {},
                    "timestamp_utc": datetime.now(UTC),
                    "future_field": "ignored",
                },
            ),
        ],
    )
    def test_additive_models_ignore_extra_fields_and_are_frozen(
        self,
        model_class: type[Any],
        payload: dict[str, Any],
    ) -> None:
        """Verify view and AuditEvent models ignore unknown fields and remain immutable."""
        instance = model_class.model_validate(payload)
        assert not hasattr(instance, "future_field")
        first_field = next(iter(payload.keys()))
        with pytest.raises(ValidationError):
            setattr(instance, first_field, None)
