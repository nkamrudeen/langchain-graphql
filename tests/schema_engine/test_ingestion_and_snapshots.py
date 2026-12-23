"""Unit tests for bounded offline schema ingestion and immutable SchemaCatalog snapshots."""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import graphql
import pytest
from pydantic import ValidationError

from langchain_graphql.schema_engine import (
    CatalogViewLimits,
    ErrorCategory,
    ErrorCode,
    SchemaCatalog,
    SchemaEngineError,
    SchemaIngestionLimits,
    SchemaPolicy,
    SourceKind,
)
from tests.schema_engine.helpers import RICH_SCHEMA_SDL, build_introspection_payload

SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _wrap_oftype(depth: int) -> dict[str, Any]:
    """Build a nested GraphQL introspection LIST/NON_NULL ofType chain iteratively."""
    node: dict[str, Any] = {"kind": "SCALAR", "name": "String", "ofType": None}
    for index in range(depth):
        wrapper_kind = "LIST" if index % 2 == 0 else "NON_NULL"
        node = {"kind": wrapper_kind, "name": None, "ofType": node}
    return node


def _build_nested_mapping(depth: int) -> dict[str, Any]:
    """Construct an iteratively nested Python dictionary of the requested depth."""
    current: dict[str, Any] = {"leaf": 1}
    for _ in range(depth):
        current = {"nested": current}
    return current


class TestSdlIngestionAndLimits:
    """Verify bounded SDL ingestion and pre-materialization caps (INV-1, G-1)."""

    def test_from_sdl_creates_immutable_utc_snapshot(self, rich_sdl: str) -> None:
        """Verify from_sdl sets SourceKind.SDL, UTC timestamp, version, policy, and digests."""
        expected_policy = SchemaPolicy(metadata_policy="sanitize")
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=expected_policy,
            schema_version="2026.1",
        )
        assert catalog.source_kind == SourceKind.SDL
        assert catalog.schema_version == "2026.1"
        assert catalog.policy == expected_policy
        with pytest.raises(ValidationError):
            catalog.policy.allow_mutations = False  # type: ignore[misc]
        with pytest.raises(ValidationError, match="mutations are disabled"):
            SchemaPolicy(allow_mutations=True)
        assert isinstance(catalog.loaded_at_utc, datetime)
        assert catalog.loaded_at_utc.tzinfo is not None
        assert catalog.loaded_at_utc.utcoffset() == timedelta(0)
        assert SHA256_HEX_PATTERN.match(catalog.schema_fingerprint)
        assert SHA256_HEX_PATTERN.match(catalog.policy_fingerprint)

    @pytest.mark.parametrize(
        "invalid_sdl",
        [
            "type Query { broken(",
            "type Query { field: UndefinedReturnType }",
            "interface Node { id: ID! } type User implements Node { name: String }",
        ],
    )
    def test_from_sdl_rejects_malformed_or_invalid_schema(
        self, invalid_sdl: str
    ) -> None:
        """Verify syntax errors and invalid schemas raise terminal SCHEMA_INGESTION_ERROR."""
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl(invalid_sdl)
        assert error_capture.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR
        assert error_capture.value.error.category == ErrorCategory.TERMINAL
        assert error_capture.value.error.retryable is False

    def test_from_sdl_enforces_utf8_byte_limit(self) -> None:
        """Verify max_schema_bytes passes at exact UTF-8 byte length and fails one byte below."""
        multibyte_sdl = '"""éééééééééé"""\ntype Query { ping: String }'
        encoded_length = len(multibyte_sdl.encode("utf-8"))
        assert len(multibyte_sdl) < encoded_length

        exact_catalog = SchemaCatalog.from_sdl(
            multibyte_sdl,
            ingestion_limits=SchemaIngestionLimits(max_schema_bytes=encoded_length),
        )
        assert SHA256_HEX_PATTERN.match(exact_catalog.schema_fingerprint)

        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl(
                multibyte_sdl,
                ingestion_limits=SchemaIngestionLimits(
                    max_schema_bytes=encoded_length - 1
                ),
            )
        assert error_capture.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED
        assert error_capture.value.error.category == ErrorCategory.TERMINAL

    @pytest.mark.parametrize(
        ("sdl_text", "limit_overrides"),
        [
            (
                "type Query { a: String b: String c: String d: String }",
                {"max_schema_tokens": 8},
            ),
            (
                "# c1\n# c2\n# c3\n# c4\n# c5\ntype Query { ping: String }",
                {"max_schema_comments": 3},
            ),
            (
                "type Query { a: A } type A { id: ID } type B { id: ID } type C { id: ID }",
                {"max_types": 2},
            ),
            (
                "type Query { f1: String f2: String f3: String }",
                {"max_fields_per_type": 2},
            ),
            (
                "type Query { f1: String } extend type Query { f2: String f3: String }",
                {"max_fields_per_type": 2},
            ),
            (
                "enum Status { ONE TWO THREE } type Query { status: Status }",
                {"max_fields_per_type": 2},
            ),
            (
                "input Filter { f1: String f2: String f3: String } type Query { find(f: Filter): String }",
                {"max_fields_per_type": 2},
            ),
            (
                (
                    "type A { id: ID } type B { id: ID } type C { id: ID } "
                    "union AnyItem = A | B | C type Query { item: AnyItem }"
                ),
                {"max_fields_per_type": 2},
            ),
            (
                "type Query { search(a: String, b: String, c: String): String }",
                {"max_args_per_field": 2},
            ),
            (
                "type Query { nested: [[[[[String]]]]] }",
                {"max_oftype_depth": 4},
            ),
            (
                "type Query { requiredList: [String!]! }",
                {"max_oftype_depth": 2},
            ),
        ],
    )
    def test_from_sdl_enforces_pre_materialization_ast_limits(
        self,
        sdl_text: str,
        limit_overrides: dict[str, int],
    ) -> None:
        """Verify token, comment, type, aggregated field, argument, and ofType caps fail closed."""
        limits = SchemaIngestionLimits(**limit_overrides)
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl(sdl_text, ingestion_limits=limits)
        assert error_capture.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED
        assert error_capture.value.error.category == ErrorCategory.TERMINAL

    def test_from_sdl_passes_at_exact_field_argument_and_oftype_boundaries(
        self,
    ) -> None:
        """Verify schemas matching exact field, argument, and NonNull/List ofType caps pass."""
        boundary_sdl = (
            "type Query { first(a: String, b: Int): [String!]! second: String }"
        )
        catalog = SchemaCatalog.from_sdl(
            boundary_sdl,
            ingestion_limits=SchemaIngestionLimits(
                max_fields_per_type=2,
                max_args_per_field=2,
                max_oftype_depth=3,
            ),
        )
        assert SHA256_HEX_PATTERN.match(catalog.schema_fingerprint)

    def test_from_sdl_contains_recursion_error_as_schema_limit_exceeded(self) -> None:
        """Verify deeply nested SDL wrappers never leak uncaught RecursionError."""
        extreme_nested_type = "[" * 1500 + "String" + "]" * 1500
        extreme_sdl = f"type Query {{ deep: {extreme_nested_type} }}"
        limits = SchemaIngestionLimits(max_oftype_depth=2000)
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl(extreme_sdl, ingestion_limits=limits)
        assert error_capture.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED
        assert error_capture.value.error.category == ErrorCategory.TERMINAL


class TestSdlFileIngestion:
    """Verify trusted host file ingestion and OS path/exception redaction (INV-1, G-1)."""

    def test_from_sdl_file_matches_from_sdl_fingerprint_and_sets_source_kind(
        self,
        tmp_path: Path,
        rich_sdl: str,
    ) -> None:
        """Verify from_sdl_file reads UTF-8 SDL via Path/str and matches from_sdl fingerprint."""
        schema_file = tmp_path / "service_schema.graphql"
        schema_file.write_text(rich_sdl, encoding="utf-8")

        from_text_catalog = SchemaCatalog.from_sdl(rich_sdl)
        from_path_catalog = SchemaCatalog.from_sdl_file(
            schema_file, schema_version="file-v1"
        )
        from_string_catalog = SchemaCatalog.from_sdl_file(str(schema_file))

        assert from_path_catalog.source_kind == SourceKind.SDL_FILE
        assert from_path_catalog.schema_version == "file-v1"
        assert (
            from_path_catalog.schema_fingerprint == from_text_catalog.schema_fingerprint
        )
        assert (
            from_string_catalog.schema_fingerprint
            == from_text_catalog.schema_fingerprint
        )

    def test_from_sdl_file_rejects_oversized_file_without_leaking_host_path(
        self,
        tmp_path: Path,
        rich_sdl: str,
    ) -> None:
        """Verify oversized SDL files fail closed with SCHEMA_LIMIT_EXCEEDED and redacted path."""
        secret_directory = tmp_path / "private_host_dir_sentinel"
        secret_directory.mkdir()
        schema_file = secret_directory / "secret_schema_name.graphql"
        schema_file.write_text(rich_sdl, encoding="utf-8")

        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl_file(
                schema_file,
                ingestion_limits=SchemaIngestionLimits(max_schema_bytes=32),
            )
        canonical = error_capture.value.error
        assert canonical.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED
        assert canonical.category == ErrorCategory.TERMINAL
        serialized_error = f"{canonical.message} {canonical.details}"
        assert "private_host_dir_sentinel" not in serialized_error
        assert "secret_schema_name.graphql" not in serialized_error

    def test_from_sdl_file_redacts_os_path_and_exception_on_missing_file(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify missing SDL files raise SCHEMA_INGESTION_ERROR without leaking OS paths."""
        missing_file = (
            tmp_path / "sensitive_folder_99" / "nonexistent_schema_88.graphql"
        )
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_sdl_file(missing_file)
        canonical = error_capture.value.error
        assert canonical.code == ErrorCode.SCHEMA_INGESTION_ERROR
        assert canonical.category == ErrorCategory.TERMINAL
        serialized_error = f"{canonical.message} {canonical.details}"
        assert "sensitive_folder_99" not in serialized_error
        assert "nonexistent_schema_88.graphql" not in serialized_error
        assert "FileNotFoundError" not in serialized_error


class TestIntrospectionIngestionAndNormalization:
    """Verify bounded introspection ingestion and tolerant spec normalization (INV-1, G-1)."""

    @pytest.mark.parametrize("wrapped_in_data", [False, True])
    @pytest.mark.parametrize("representation", ["mapping", "str", "bytes"])
    def test_from_introspection_accepts_wrappers_and_input_types(
        self,
        rich_sdl: str,
        wrapped_in_data: bool,
        representation: str,
    ) -> None:
        """Verify Mapping, str, and bytes payloads in both wrapper shapes match SDL fingerprint."""
        mapping_payload = build_introspection_payload(
            rich_sdl, wrapped_in_data=wrapped_in_data
        )
        encoded_json = json.dumps(mapping_payload)
        payload: Any = (
            mapping_payload
            if representation == "mapping"
            else encoded_json
            if representation == "str"
            else encoded_json.encode("utf-8")
        )

        sdl_catalog = SchemaCatalog.from_sdl(rich_sdl)
        introspection_catalog = SchemaCatalog.from_introspection(payload)

        assert introspection_catalog.source_kind == SourceKind.INTROSPECTION
        assert introspection_catalog.loaded_at_utc.utcoffset() == timedelta(0)
        assert (
            introspection_catalog.schema_fingerprint == sdl_catalog.schema_fingerprint
        )

    def test_from_introspection_tolerates_2018_omissions_and_additive_fields(
        self,
    ) -> None:
        """Verify omitted legacy spec fields and unknown future fields ingest cleanly."""
        minimal_sdl = """
        input FilterInput { label: String = "default" }
        type Query { find(filter: FilterInput): String }
        """
        payload = build_introspection_payload(minimal_sdl)
        schema_object = payload["__schema"]
        schema_object.pop("subscriptionType", None)
        schema_object["futureSchemaFlag"] = True
        for type_entry in schema_object["types"]:
            type_entry.pop("specifiedByURL", None)
            type_entry["isOneOf"] = False
            type_entry["futureTypeAnnotation"] = "vnext"
            for input_field in type_entry.get("inputFields") or ():
                input_field.pop("isDeprecated", None)
                input_field.pop("deprecationReason", None)
            for field_entry in type_entry.get("fields") or ():
                for argument_entry in field_entry.get("args") or ():
                    argument_entry.pop("isDeprecated", None)
                    argument_entry.pop("deprecationReason", None)
        for directive_entry in schema_object.get("directives") or ():
            directive_entry.pop("isRepeatable", None)

        catalog = SchemaCatalog.from_introspection(payload)
        assert catalog.source_kind == SourceKind.INTROSPECTION
        assert SHA256_HEX_PATTERN.match(catalog.schema_fingerprint)

    @pytest.mark.parametrize(
        "malformed_payload",
        [
            "{not valid json",
            b"\xff\xfe",
            b'{"unexpected": {}}',
            "[]",
            {"data": {"__schema": None}},
        ],
    )
    def test_from_introspection_rejects_malformed_payloads(
        self,
        malformed_payload: Any,
    ) -> None:
        """Verify malformed or invalid-UTF-8 introspection payloads raise SCHEMA_INGESTION_ERROR."""
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_introspection(malformed_payload)
        assert error_capture.value.error.code == ErrorCode.SCHEMA_INGESTION_ERROR
        assert error_capture.value.error.category == ErrorCategory.TERMINAL

    def test_from_introspection_enforces_str_and_bytes_utf8_byte_limits(self) -> None:
        """Verify str and bytes payloads enforce exact UTF-8 byte length against max_schema_bytes."""
        payload = build_introspection_payload(
            '"""éééééééé"""\ntype Query { ping: String }'
        )
        encoded_str = json.dumps(payload, ensure_ascii=False)
        encoded_bytes = encoded_str.encode("utf-8")
        assert len(encoded_str) < len(encoded_bytes)

        for representation in (encoded_str, encoded_bytes):
            exact_catalog = SchemaCatalog.from_introspection(
                representation,
                ingestion_limits=SchemaIngestionLimits(
                    max_schema_bytes=len(encoded_bytes)
                ),
            )
            assert exact_catalog.source_kind == SourceKind.INTROSPECTION

            with pytest.raises(SchemaEngineError) as byte_error:
                SchemaCatalog.from_introspection(
                    representation,
                    ingestion_limits=SchemaIngestionLimits(
                        max_schema_bytes=len(encoded_bytes) - 1
                    ),
                )
            assert byte_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

    def test_from_introspection_allows_shared_non_cyclic_mapping_references(
        self,
    ) -> None:
        """Verify shared non-cyclic Mapping subgraphs succeed under active-path cycle detection."""
        payload = build_introspection_payload(
            "type Query { first: String second: String }"
        )
        shared_string_type = {"kind": "SCALAR", "name": "String", "ofType": None}
        for type_entry in payload["__schema"]["types"]:
            if type_entry["name"] == "Query":
                for field_entry in type_entry["fields"]:
                    field_entry["type"] = shared_string_type

        catalog = SchemaCatalog.from_introspection(payload)
        assert catalog.source_kind == SourceKind.INTROSPECTION
        assert SHA256_HEX_PATTERN.match(catalog.schema_fingerprint)

    def test_from_introspection_contains_build_client_schema_recursion_error(
        self,
    ) -> None:
        """Verify RecursionError inside build_client_schema is contained as SCHEMA_LIMIT_EXCEEDED."""
        payload = build_introspection_payload("type Query { ping: String }")
        for type_entry in payload["__schema"]["types"]:
            if type_entry["name"] == "Query":
                type_entry["fields"][0]["type"] = _wrap_oftype(1500)

        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_introspection(
                payload,
                ingestion_limits=SchemaIngestionLimits(
                    max_json_depth=5000,
                    max_json_elements=100_000,
                    max_oftype_depth=2000,
                ),
            )
        assert error_capture.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED
        assert error_capture.value.error.category == ErrorCategory.TERMINAL

    def test_from_introspection_enforces_pre_json_loads_depth_and_element_bounds(
        self,
    ) -> None:
        """Verify str/bytes payloads breach max_json_depth and max_json_elements iteratively."""
        deep_json = '{"a":' * 1200 + "1" + "}" * 1200
        moderate_deep_json = '{"a":' * 20 + "1" + "}" * 20
        for nested_payload in (
            deep_json,
            moderate_deep_json,
            moderate_deep_json.encode("utf-8"),
        ):
            with pytest.raises(SchemaEngineError) as depth_error:
                SchemaCatalog.from_introspection(
                    nested_payload,
                    ingestion_limits=SchemaIngestionLimits(max_json_depth=16),
                )
            assert depth_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        wide_json = json.dumps({"__schema": {"items": list(range(100))}}).encode(
            "utf-8"
        )
        with pytest.raises(SchemaEngineError) as element_error:
            SchemaCatalog.from_introspection(
                wide_json,
                ingestion_limits=SchemaIngestionLimits(max_json_elements=25),
            )
        assert element_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

    def test_from_introspection_enforces_mapping_byte_depth_and_element_limits(
        self,
    ) -> None:
        """Verify pre-parsed Mapping inputs enforce byte, depth, and element limits."""
        payload = build_introspection_payload(RICH_SCHEMA_SDL)
        with pytest.raises(SchemaEngineError) as byte_error:
            SchemaCatalog.from_introspection(
                payload,
                ingestion_limits=SchemaIngestionLimits(max_schema_bytes=128),
            )
        assert byte_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        deep_mapping = {"__schema": _build_nested_mapping(40)}
        with pytest.raises(SchemaEngineError) as depth_error:
            SchemaCatalog.from_introspection(
                deep_mapping,
                ingestion_limits=SchemaIngestionLimits(max_json_depth=12),
            )
        assert depth_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        with pytest.raises(SchemaEngineError) as element_error:
            SchemaCatalog.from_introspection(
                payload,
                ingestion_limits=SchemaIngestionLimits(max_json_elements=20),
            )
        assert element_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

    def test_from_introspection_detects_cyclic_mapping_without_recursion_error(
        self,
    ) -> None:
        """Verify cyclic Mapping inputs fail closed iteratively as terminal SchemaEngineError."""
        cyclic_payload: dict[str, Any] = {"__schema": {}}
        cyclic_payload["__schema"]["cycle"] = cyclic_payload
        with pytest.raises(SchemaEngineError) as error_capture:
            SchemaCatalog.from_introspection(cyclic_payload)
        assert error_capture.value.error.category == ErrorCategory.TERMINAL
        assert error_capture.value.error.code in {
            ErrorCode.SCHEMA_INGESTION_ERROR,
            ErrorCode.SCHEMA_LIMIT_EXCEEDED,
        }

    def test_from_introspection_enforces_oftype_and_schema_shape_caps(self) -> None:
        """Verify max_oftype_depth (exact boundary, moderate, extreme), types, fields, and args."""
        base_payload = build_introspection_payload(
            "type Query { ping(a: String, b: String): String }"
        )

        exact_oftype_payload = copy.deepcopy(base_payload)
        for type_entry in exact_oftype_payload["__schema"]["types"]:
            if type_entry["name"] == "Query":
                type_entry["fields"][0]["type"] = _wrap_oftype(8)
        exact_catalog = SchemaCatalog.from_introspection(
            exact_oftype_payload,
            ingestion_limits=SchemaIngestionLimits(max_oftype_depth=8),
        )
        assert exact_catalog.source_kind == SourceKind.INTROSPECTION

        for over_depth in (9, 1500):
            over_oftype_payload = copy.deepcopy(base_payload)
            for type_entry in over_oftype_payload["__schema"]["types"]:
                if type_entry["name"] == "Query":
                    type_entry["fields"][0]["type"] = _wrap_oftype(over_depth)
            with pytest.raises(SchemaEngineError) as oftype_error:
                SchemaCatalog.from_introspection(
                    over_oftype_payload,
                    ingestion_limits=SchemaIngestionLimits(
                        max_json_depth=5000,
                        max_json_elements=100_000,
                        max_oftype_depth=8,
                    ),
                )
            assert oftype_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        with pytest.raises(SchemaEngineError) as args_error:
            SchemaCatalog.from_introspection(
                base_payload,
                ingestion_limits=SchemaIngestionLimits(max_args_per_field=1),
            )
        assert args_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        wide_schema_payload = build_introspection_payload(
            "type ExtraA { id: ID } type ExtraB { id: ID } "
            "type Query { f1: ExtraA f2: ExtraB f3: String }"
        )
        with pytest.raises(SchemaEngineError) as types_error:
            SchemaCatalog.from_introspection(
                wide_schema_payload,
                ingestion_limits=SchemaIngestionLimits(max_types=2),
            )
        assert types_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED

        with pytest.raises(SchemaEngineError) as fields_error:
            SchemaCatalog.from_introspection(
                wide_schema_payload,
                ingestion_limits=SchemaIngestionLimits(max_fields_per_type=2),
            )
        assert fields_error.value.error.code == ErrorCode.SCHEMA_LIMIT_EXCEEDED


class TestDeterministicFingerprintsAndImmutability:
    """Verify deterministic fingerprinting and immutable snapshot encapsulation (INV-2, G-1)."""

    def test_schema_fingerprint_is_independent_of_definition_order(self) -> None:
        """Verify reordering types, fields, args, and enum values yields identical fingerprints."""
        sdl_order_one = """
        enum Color { RED BLUE GREEN }
        type Beta { y: Int x: String }
        type Alpha { second(b: Int, a: String): Beta first: Color }
        type Query { alpha: Alpha beta: Beta }
        """
        sdl_order_two = """
        type Query { beta: Beta alpha: Alpha }
        type Alpha { first: Color second(a: String, b: Int): Beta }
        type Beta { x: String y: Int }
        enum Color { GREEN RED BLUE }
        """
        catalog_one = SchemaCatalog.from_sdl(sdl_order_one)
        catalog_two = SchemaCatalog.from_sdl(sdl_order_two)
        assert catalog_one.schema_fingerprint == catalog_two.schema_fingerprint

        changed_catalog = SchemaCatalog.from_sdl(
            sdl_order_one.replace("y: Int", "y: Float")
        )
        assert changed_catalog.schema_fingerprint != catalog_one.schema_fingerprint

    def test_policy_fingerprint_is_order_independent_and_excludes_operational_toggles(
        self,
    ) -> None:
        """Verify policy_fingerprint ignores frozenset order and fail_closed_audit/view_limits."""
        policy_one = SchemaPolicy(
            allow_mutations=False,
            query_allowlist=frozenset(["zeta", "alpha", "middle"]),
            query_denylist=frozenset(["secret_b", "secret_a"]),
            metadata_policy="sanitize",
        )
        policy_two = SchemaPolicy(
            allow_mutations=False,
            query_allowlist=frozenset(["middle", "zeta", "alpha"]),
            query_denylist=frozenset(["secret_a", "secret_b"]),
            metadata_policy="sanitize",
        )
        catalog_one = SchemaCatalog.from_sdl(
            RICH_SCHEMA_SDL,
            policy=policy_one,
            fail_closed_audit=False,
            schema_version="v1",
            view_limits=CatalogViewLimits(summary_max_bytes=4096),
        )
        catalog_two = SchemaCatalog.from_sdl(
            RICH_SCHEMA_SDL,
            policy=policy_two,
            fail_closed_audit=True,
            schema_version="v2",
            view_limits=CatalogViewLimits(summary_max_bytes=2048),
        )
        assert catalog_one.policy_fingerprint == catalog_two.policy_fingerprint

        altered_catalog = SchemaCatalog.from_sdl(
            RICH_SCHEMA_SDL,
            policy=SchemaPolicy(allow_mutations=False),
        )
        assert altered_catalog.policy_fingerprint != catalog_one.policy_fingerprint

    def test_catalog_hides_raw_graphql_schema_and_isolates_caller_payload(self) -> None:
        """Verify SchemaCatalog never exposes GraphQLSchema publicly or reflects input edits."""
        payload = build_introspection_payload(RICH_SCHEMA_SDL)
        catalog = SchemaCatalog.from_introspection(payload)

        public_attributes = [name for name in dir(catalog) if not name.startswith("_")]
        for attribute_name in public_attributes:
            attribute_value = getattr(catalog, attribute_name)
            assert not isinstance(attribute_value, graphql.GraphQLSchema)

        with pytest.raises((AttributeError, TypeError)):
            catalog.schema_fingerprint = "tampered"  # type: ignore[misc]

        original_fingerprint = catalog.schema_fingerprint
        payload["__schema"]["types"].clear()
        assert catalog.schema_fingerprint == original_fingerprint
