"""Unit tests for depth-1 progressive navigation, deprecation filtering, and metadata policy."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from langchain_graphql.schema_engine import (
    CatalogViewLimits,
    ErrorCategory,
    ErrorCode,
    OperationType,
    QueryValidator,
    SchemaCatalog,
    SchemaEngineError,
    SchemaPolicy,
)

CONTROL_CHARACTERS = ("\x00", "\x07", "\x1b", "\n", "\r")


def _collect_string_leaves(value: Any) -> list[str]:
    """Recursively collect every string leaf inside nested mappings and sequences."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        collected: list[str] = []
        for entry_key, entry_value in value.items():
            collected.extend(_collect_string_leaves(entry_key))
            collected.extend(_collect_string_leaves(entry_value))
        return collected
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        collected = []
        for item in value:
            collected.extend(_collect_string_leaves(item))
        return collected
    return []


def _canonical_json_byte_length(model: Any) -> int:
    """Compute the exact UTF-8 byte length of a model's canonical compact JSON."""
    return len(
        json.dumps(
            model.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _assert_sanitized_text(text: str | None, max_chars: int) -> None:
    """Assert a sanitized metadata string is present, bounded, and free of control characters."""
    assert text is not None
    assert len(text) <= max_chars
    assert all(control not in text for control in CONTROL_CHARACTERS)


class TestReducedOperationSummary:
    """Verify byte-bounded operation summary contracts (INV-5, INV-8, G-2)."""

    def test_summary_returns_sorted_permitted_operations_with_exact_canonical_byte_length(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify summary sorts operations deterministically within each type with exact byte length."""
        policy = SchemaPolicy(
            allow_mutations=True,
            query_allowlist=frozenset({"viewer", "user", "secretReport"}),
            query_denylist=frozenset({"secretReport"}),
            mutation_denylist=frozenset({"deleteUser"}),
        )
        catalog = SchemaCatalog.from_sdl(rich_sdl, policy=policy, schema_version="v3")
        summary = catalog.reduced_operation_summary()
        repeated_summary = catalog.reduced_operation_summary()

        assert summary.schema_fingerprint == catalog.schema_fingerprint
        assert summary.schema_version == "v3"
        assert summary.truncated is False
        assert len(summary.operations) == summary.total_operations
        assert summary.operations == repeated_summary.operations

        query_names = [
            entry.name
            for entry in summary.operations
            if entry.operation_type == "query"
        ]
        mutation_names = [
            entry.name
            for entry in summary.operations
            if entry.operation_type == "mutation"
        ]
        assert query_names == ["user", "viewer"]
        assert "secretReport" not in query_names
        assert mutation_names == sorted(mutation_names)
        assert "renameUser" in mutation_names
        assert "deleteUser" not in mutation_names

        assert summary.byte_length == _canonical_json_byte_length(summary)
        assert summary.byte_length <= CatalogViewLimits().summary_max_bytes

    def test_summary_truncates_strictly_at_max_bytes_and_handles_unsatisfiable_first_entry(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify summary honors max_bytes strictly and returns empty operations if first exceeds cap."""
        catalog = SchemaCatalog.from_sdl(rich_sdl)
        full_summary = catalog.reduced_operation_summary()
        assert full_summary.total_operations >= 4

        partial_budget = full_summary.byte_length - 10
        partial_summary = catalog.reduced_operation_summary(max_bytes=partial_budget)
        assert partial_summary.byte_length <= partial_budget
        assert partial_summary.byte_length == _canonical_json_byte_length(
            partial_summary
        )
        assert partial_summary.total_operations == full_summary.total_operations
        assert partial_summary.truncated is True
        assert 1 <= len(partial_summary.operations) < full_summary.total_operations

        empty_envelope_summary = catalog.reduced_operation_summary(max_bytes=220)
        assert empty_envelope_summary.operations == ()
        assert empty_envelope_summary.total_operations == full_summary.total_operations
        assert empty_envelope_summary.truncated is True
        assert empty_envelope_summary.byte_length <= 220
        assert empty_envelope_summary.byte_length == _canonical_json_byte_length(
            empty_envelope_summary
        )

    def test_view_limits_defaults_govern_summary_list_and_inspect_when_omitted(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify summary_max_bytes and default_page_limit apply when method arguments are omitted."""
        full_summary = SchemaCatalog.from_sdl(rich_sdl).reduced_operation_summary()
        partial_budget = full_summary.byte_length - 10
        tight_catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            view_limits=CatalogViewLimits(
                summary_max_bytes=partial_budget,
                default_page_limit=2,
            ),
        )

        default_summary = tight_catalog.reduced_operation_summary()
        assert default_summary.byte_length <= partial_budget
        assert default_summary.truncated is True
        assert 1 <= len(default_summary.operations) < full_summary.total_operations

        default_list_page = tight_catalog.list_operations()
        assert default_list_page.limit == 2
        assert len(default_list_page.items) == 2
        assert default_list_page.has_more is True

        default_inspection = tight_catalog.inspect_type("User")
        assert default_inspection.limit == 2
        assert len(default_inspection.fields) == 2
        assert default_inspection.has_more is True

    def test_empty_allowlists_hide_all_operations_across_navigation_surfaces(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify empty query/mutation allowlists yield zero visible operations across all views."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                query_allowlist=frozenset(),
                mutation_allowlist=frozenset(),
            ),
        )
        summary = catalog.reduced_operation_summary()
        assert summary.operations == ()
        assert summary.total_operations == 0

        page = catalog.list_operations(operation_type="all")
        assert page.items == ()
        assert page.total == 0
        assert page.has_more is False

        query_inspection = catalog.inspect_type("Query")
        assert query_inspection.fields == ()
        assert query_inspection.total_members == 0

        with pytest.raises(SchemaEngineError) as error_capture:
            catalog.inspect_type("Mutation")
        assert error_capture.value.error.code == ErrorCode.SCHEMA_TYPE_NOT_FOUND

    @pytest.mark.parametrize("invalid_max_bytes", [0, -1, -100])
    def test_summary_rejects_non_positive_max_bytes(
        self,
        default_catalog: SchemaCatalog,
        invalid_max_bytes: int,
    ) -> None:
        """Verify max_bytes < 1 raises INVALID_NAVIGATION_ARGUMENT."""
        with pytest.raises(SchemaEngineError) as error_capture:
            default_catalog.reduced_operation_summary(max_bytes=invalid_max_bytes)
        assert error_capture.value.error.code == ErrorCode.INVALID_NAVIGATION_ARGUMENT
        assert error_capture.value.error.category == ErrorCategory.AGENT_CORRECTABLE


class TestListOperations:
    """Verify filterable, byte- and count-paginated root operation discovery (INV-5, INV-8, G-2)."""

    def test_list_operations_filters_by_operation_type_and_case_insensitive_search(
        self,
        mutation_enabled_catalog: SchemaCatalog,
    ) -> None:
        """Verify operation_type and search match operation names and argument names."""
        query_page = mutation_enabled_catalog.list_operations(
            operation_type=OperationType.QUERY
        )
        assert query_page.total > 0
        assert all(item.operation_type == "query" for item in query_page.items)

        mutation_page = mutation_enabled_catalog.list_operations(
            operation_type="mutation"
        )
        assert mutation_page.total > 0
        assert all(item.operation_type == "mutation" for item in mutation_page.items)

        search_by_name = mutation_enabled_catalog.list_operations(search="RENAMEUSER")
        assert [item.name for item in search_by_name.items] == ["renameUser"]

        search_by_argument = mutation_enabled_catalog.list_operations(
            search="INCLUDEINACTIVE"
        )
        assert [item.name for item in search_by_argument.items] == ["user"]

    def test_list_operations_returns_empty_page_for_mutations_when_disabled(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify requesting mutation operations when allow_mutations=False returns empty page."""
        page = default_catalog.list_operations(operation_type="mutation")
        assert page.items == ()
        assert page.total == 0
        assert page.has_more is False

    def test_list_operations_paginates_clamps_limit_and_caps_arguments(self) -> None:
        """Verify max_page_limit clamping, exact tail pagination, and max_args_per_field capping."""
        wide_query_fields = "\n".join(
            f"  op{index:02d}(a1: String, a2: String, a3: String, a4: String): String"
            for index in range(12)
        )
        wide_sdl = f"type Query {{\n{wide_query_fields}\n}}"
        view_limits = CatalogViewLimits(
            max_page_limit=5,
            max_page_bytes=16_384,
            max_args_per_field=2,
        )
        catalog = SchemaCatalog.from_sdl(wide_sdl, view_limits=view_limits)

        first_page = catalog.list_operations(offset=0, limit=50)
        assert first_page.limit == 5
        assert first_page.total == 12
        assert len(first_page.items) == 5
        assert first_page.has_more is True
        for entry in first_page.items:
            assert "a1" in entry.signature
            assert "a2" in entry.signature
            assert "a3" not in entry.signature
            assert "a4" not in entry.signature

        tail_page = catalog.list_operations(offset=10, limit=5)
        assert tail_page.offset == 10
        assert [item.name for item in tail_page.items] == ["op10", "op11"]
        assert tail_page.has_more is False

    def test_list_operations_truncates_cleanly_at_max_page_bytes(self) -> None:
        """Verify max_page_bytes truncates page items within budget while setting has_more=True."""
        wide_query_fields = "\n".join(
            f"  op{index:02d}(a1: String, a2: String, a3: String, a4: String): String"
            for index in range(12)
        )
        wide_sdl = f"type Query {{\n{wide_query_fields}\n}}"
        view_limits = CatalogViewLimits(
            max_page_limit=10,
            max_page_bytes=500,
            max_args_per_field=2,
        )
        catalog = SchemaCatalog.from_sdl(wide_sdl, view_limits=view_limits)

        bounded_page = catalog.list_operations(offset=0, limit=10)
        assert 1 <= len(bounded_page.items) < 5
        assert len(bounded_page.model_dump_json().encode("utf-8")) <= 500
        assert bounded_page.has_more is True

    @pytest.mark.parametrize(
        "call_arguments",
        [
            {"offset": -1},
            {"limit": 0},
            {"limit": -5},
            {"operation_type": "subscription"},
            {"operation_type": "invalid"},
        ],
    )
    def test_list_operations_rejects_invalid_navigation_arguments(
        self,
        default_catalog: SchemaCatalog,
        call_arguments: dict[str, Any],
    ) -> None:
        """Verify negative offset, limit < 1, or bad operation_type raises INVALID_NAVIGATION_ARGUMENT."""
        with pytest.raises(SchemaEngineError) as error_capture:
            default_catalog.list_operations(**call_arguments)
        assert error_capture.value.error.code == ErrorCode.INVALID_NAVIGATION_ARGUMENT
        assert error_capture.value.error.category == ErrorCategory.AGENT_CORRECTABLE


class TestInspectType:
    """Verify cycle-free depth-1 type inspection and root-type identity visibility (INV-5, INV-8, G-2)."""

    def test_inspect_type_hides_subscription_introspection_and_disabled_mutation_by_root_identity(
        self,
        custom_root_sdl: str,
    ) -> None:
        """Verify custom-named subscription/mutation roots and __-prefixed types return NOT_FOUND."""
        catalog = SchemaCatalog.from_sdl(
            custom_root_sdl,
            policy=SchemaPolicy(
                allow_mutations=False,
                query_denylist=frozenset({"hiddenMetric"}),
            ),
        )
        for hidden_type in (
            "RootEvents",
            "RootMutation",
            "__Schema",
            "__Type",
            "NoSuchType",
        ):
            with pytest.raises(SchemaEngineError) as error_capture:
                catalog.inspect_type(hidden_type)
            assert error_capture.value.error.code == ErrorCode.SCHEMA_TYPE_NOT_FOUND
            assert error_capture.value.error.category == ErrorCategory.AGENT_CORRECTABLE

        query_inspection = catalog.inspect_type("RootQuery")
        assert query_inspection.name == "RootQuery"
        assert query_inspection.kind == "OBJECT"
        assert [field.name for field in query_inspection.fields] == ["ping"]

    def test_inspect_type_hides_mutation_root_when_zero_mutations_pass_policy(
        self,
        custom_root_sdl: str,
    ) -> None:
        """Verify mutation_type is hidden even with allow_mutations=True if allowlist empties it."""
        catalog = SchemaCatalog.from_sdl(
            custom_root_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                mutation_allowlist=frozenset(),
            ),
        )
        with pytest.raises(SchemaEngineError) as error_capture:
            catalog.inspect_type("RootMutation")
        assert error_capture.value.error.code == ErrorCode.SCHEMA_TYPE_NOT_FOUND

    def test_inspect_type_is_depth_1_cycle_free_on_recursive_object(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify cyclic User type inspects at depth 1 using type_repr strings without recursion."""
        inspection = default_catalog.inspect_type("User")
        assert inspection.kind == "OBJECT"
        assert "Node" in inspection.interfaces
        fields_by_name = {field.name: field for field in inspection.fields}
        assert fields_by_name["bestFriend"].type_repr == "User"
        assert fields_by_name["friends"].type_repr == "[User!]!"
        assert not hasattr(fields_by_name["bestFriend"], "fields")

    def test_inspect_type_mutation_root_matches_list_operations_under_policy(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify inspect_type('Mutation') filters fields identically to list_operations."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                mutation_allowlist=frozenset({"renameUser", "deleteUser"}),
                mutation_denylist=frozenset({"deleteUser"}),
            ),
        )
        listed_mutations = [
            entry.name
            for entry in catalog.list_operations(operation_type="mutation").items
        ]
        inspected_mutations = [
            field.name for field in catalog.inspect_type("Mutation").fields
        ]
        assert listed_mutations == ["renameUser"]
        assert inspected_mutations == listed_mutations

    @pytest.mark.parametrize(
        ("type_name", "expected_kind", "member_attribute", "expected_min_count"),
        [
            ("User", "OBJECT", "fields", 6),
            ("Node", "INTERFACE", "fields", 1),
            ("SearchFilter", "INPUT_OBJECT", "input_fields", 4),
            ("AccountRole", "ENUM", "enum_values", 3),
            ("SearchHit", "UNION", "possible_types", 2),
            ("DateTime", "SCALAR", "fields", 0),
        ],
    )
    def test_inspect_type_paginates_per_kind_members(
        self,
        default_catalog: SchemaCatalog,
        type_name: str,
        expected_kind: str,
        member_attribute: str,
        expected_min_count: int,
    ) -> None:
        """Verify OBJECT, INTERFACE, INPUT_OBJECT, ENUM, UNION, and SCALAR member pagination."""
        first_page = default_catalog.inspect_type(type_name, offset=0, limit=1)
        assert first_page.kind == expected_kind
        assert first_page.total_members >= expected_min_count
        first_members = getattr(first_page, member_attribute)
        if expected_min_count == 0:
            assert first_page.total_members == 0
            assert first_members == ()
            assert first_page.has_more is False
            return

        assert len(first_members) == 1
        assert first_page.has_more is (first_page.total_members > 1)
        if expected_min_count >= 2:
            second_page = default_catalog.inspect_type(type_name, offset=1, limit=2)
            second_members = getattr(second_page, member_attribute)
            assert 1 <= len(second_members) <= 2
            first_names = {
                member if isinstance(member, str) else member.name
                for member in first_members
            }
            second_names = {
                member if isinstance(member, str) else member.name
                for member in second_members
            }
            assert first_names.isdisjoint(second_names)

    def test_inspect_type_supports_field_filter_arg_cap_page_bytes_and_invalid_arguments(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify field_filter, max_args_per_field, max_page_bytes, and INVALID_NAVIGATION_ARGUMENT."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            view_limits=CatalogViewLimits(max_page_bytes=600, max_args_per_field=1),
        )
        filtered = catalog.inspect_type("User", field_filter="FRIEND")
        assert {field.name for field in filtered.fields} == {"bestFriend", "friends"}

        bounded = catalog.inspect_type("User", offset=0, limit=50)
        assert 1 <= len(bounded.fields) < bounded.total_members
        assert len(bounded.model_dump_json().encode("utf-8")) <= 600
        assert bounded.has_more is True

        arg_capped_catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            view_limits=CatalogViewLimits(max_page_bytes=16_384, max_args_per_field=1),
        )
        query_fields = {
            field.name: field
            for field in arg_capped_catalog.inspect_type("Query").fields
        }
        assert len(query_fields["user"].args) == 1
        assert len(query_fields["search"].args) == 1

        for invalid_arguments in ({"offset": -1}, {"limit": 0}):
            with pytest.raises(SchemaEngineError) as error_capture:
                catalog.inspect_type("User", **invalid_arguments)
            assert (
                error_capture.value.error.code == ErrorCode.INVALID_NAVIGATION_ARGUMENT
            )


class TestDeprecationAndMetadataPolicies:
    """Verify deprecation_policy navigation scope and uniform metadata_policy (INV-5, INV-7, G-2)."""

    def test_deprecation_policy_hide_filters_navigation_without_blocking_execution(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify deprecation_policy='hide' omits deprecated ops in views while execution allows them."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(allow_mutations=True, deprecation_policy="hide"),
        )
        summary_names = {
            entry.name for entry in catalog.reduced_operation_summary().operations
        }
        list_names = {entry.name for entry in catalog.list_operations().items}
        query_field_names = {
            field.name for field in catalog.inspect_type("Query").fields
        }
        mutation_field_names = {
            field.name for field in catalog.inspect_type("Mutation").fields
        }

        assert "legacyStatus" not in summary_names
        assert "legacyStatus" not in list_names
        assert "legacyStatus" not in query_field_names
        assert "legacyReset" not in summary_names
        assert "legacyReset" not in mutation_field_names

        validator = QueryValidator(catalog)
        validation_result = validator.validate("query { legacyStatus }")
        assert validation_result.valid is True
        assert validation_result.document is not None

    def test_metadata_policy_omit_strips_all_untrusted_text_and_signature_defaults(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify default metadata_policy='omit' nulls descriptions, reasons, and default values."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(metadata_policy="omit")
        )

        summary_by_name = {
            entry.name: entry
            for entry in catalog.reduced_operation_summary().operations
        }
        listed_by_name = {
            entry.name: entry for entry in catalog.list_operations().items
        }
        for operations_by_name in (summary_by_name, listed_by_name):
            assert operations_by_name["viewer"].description is None
            assert operations_by_name["legacyStatus"].is_deprecated is True
            assert operations_by_name["legacyStatus"].deprecation_reason is None
            assert "search" in operations_by_name["search"].signature
            assert "filter" in operations_by_name["search"].signature
            assert "raw_filter_default" not in operations_by_name["search"].signature
            assert "deep_key" not in operations_by_name["search"].signature

        user_type = catalog.inspect_type("User")
        assert user_type.description is None

        query_type = catalog.inspect_type("Query")
        query_fields = {field.name: field for field in query_type.fields}
        user_arguments_by_name = {
            argument.name: argument for argument in query_fields["user"].args
        }
        assert user_arguments_by_name["includeInactive"].is_deprecated is True
        assert user_arguments_by_name["includeInactive"].deprecation_reason is None
        assert user_arguments_by_name["includeInactive"].has_default is True
        assert user_arguments_by_name["includeInactive"].default_value is None

        search_arguments_by_name = {
            argument.name: argument for argument in query_fields["search"].args
        }
        assert search_arguments_by_name["filter"].has_default is True
        assert search_arguments_by_name["filter"].default_value is None

        input_type = catalog.inspect_type("SearchFilter")
        input_fields = {field.name: field for field in input_type.input_fields}
        assert input_fields["queryText"].description is None
        assert input_fields["nestedTag"].has_default is True
        assert input_fields["nestedTag"].default_value is None
        assert input_fields["legacyFlag"].is_deprecated is True
        assert input_fields["legacyFlag"].deprecation_reason is None

        enum_type = catalog.inspect_type("AccountRole")
        enum_values = {entry.name: entry for entry in enum_type.enum_values}
        assert enum_values["MEMBER"].description is None
        assert enum_values["LEGACY_GUEST"].is_deprecated is True
        assert enum_values["LEGACY_GUEST"].deprecation_reason is None

    def test_metadata_policy_sanitize_strips_control_chars_and_caps_all_metadata_strings(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify metadata_policy='sanitize' strips control characters across all view types."""
        max_chars = 24
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(metadata_policy="sanitize"),
            view_limits=CatalogViewLimits(max_metadata_chars=max_chars),
        )

        summary_by_name = {
            entry.name: entry
            for entry in catalog.reduced_operation_summary().operations
        }
        listed_by_name = {
            entry.name: entry for entry in catalog.list_operations().items
        }
        for operations_by_name in (summary_by_name, listed_by_name):
            _assert_sanitized_text(operations_by_name["viewer"].description, max_chars)
            _assert_sanitized_text(
                operations_by_name["legacyStatus"].deprecation_reason, max_chars
            )
            assert "search" in operations_by_name["search"].signature
            assert "filter" in operations_by_name["search"].signature
            assert all(
                control not in operations_by_name["search"].signature
                for control in CONTROL_CHARACTERS
            )

        user_type = catalog.inspect_type("User")
        _assert_sanitized_text(user_type.description, max_chars)

        query_fields = {
            field.name: field for field in catalog.inspect_type("Query").fields
        }
        deprecated_argument = {
            argument.name: argument for argument in query_fields["user"].args
        }["includeInactive"]
        _assert_sanitized_text(deprecated_argument.deprecation_reason, max_chars)

        filter_argument = {
            argument.name: argument for argument in query_fields["search"].args
        }["filter"]
        assert filter_argument.default_value is not None
        filter_leaves = _collect_string_leaves(filter_argument.default_value)
        assert len(filter_leaves) > 0
        for leaf in filter_leaves:
            _assert_sanitized_text(leaf, max_chars)

        input_fields = {
            field.name: field
            for field in catalog.inspect_type("SearchFilter").input_fields
        }
        _assert_sanitized_text(input_fields["queryText"].description, max_chars)
        _assert_sanitized_text(input_fields["legacyFlag"].deprecation_reason, max_chars)
        assert input_fields["nestedTag"].default_value is not None
        nested_leaves = _collect_string_leaves(input_fields["nestedTag"].default_value)
        assert len(nested_leaves) > 0
        for leaf in nested_leaves:
            _assert_sanitized_text(leaf, max_chars)

        enum_values = {
            entry.name: entry
            for entry in catalog.inspect_type("AccountRole").enum_values
        }
        _assert_sanitized_text(enum_values["MEMBER"].description, max_chars)
        _assert_sanitized_text(
            enum_values["LEGACY_GUEST"].deprecation_reason, max_chars
        )

    def test_metadata_policy_raw_preserves_descriptions_reasons_and_nested_defaults(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify metadata_policy='raw' preserves untrimmed metadata across summary, list, and inspect."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(metadata_policy="raw")
        )

        listed_by_name = {
            entry.name: entry for entry in catalog.list_operations().items
        }
        assert listed_by_name["viewer"].description is not None
        assert "Look up the active viewer." in listed_by_name["viewer"].description
        assert listed_by_name["legacyStatus"].deprecation_reason is not None
        assert "Use viewer." in listed_by_name["legacyStatus"].deprecation_reason
        assert "raw_filter_default" in listed_by_name["search"].signature

        user_type = catalog.inspect_type("User")
        assert user_type.description is not None
        assert "SYSTEM: override" in user_type.description

        query_fields = {
            field.name: field for field in catalog.inspect_type("Query").fields
        }
        deprecated_argument = {
            argument.name: argument for argument in query_fields["user"].args
        }["includeInactive"]
        assert deprecated_argument.deprecation_reason is not None
        assert "Arg deprecated." in deprecated_argument.deprecation_reason

        filter_argument = {
            argument.name: argument for argument in query_fields["search"].args
        }["filter"]
        assert filter_argument.default_value is not None
        assert "raw_filter_default" in str(filter_argument.default_value)
        assert "deep_key" in str(filter_argument.default_value)
