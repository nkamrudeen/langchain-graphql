"""Unit tests for the 10-stage offline QueryValidator pipeline and ValidatedDocument tokens."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

import graphql
import pytest

from langchain_graphql.schema_engine import (
    ErrorCategory,
    ErrorCode,
    OperationType,
    QueryValidator,
    SchemaCatalog,
    SchemaPolicy,
    ValidatedDocument,
    ValidationLimits,
)

SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _build_diamond_fragment_query(levels: int) -> str:
    """Build a valid fragment DAG whose expanded selection count grows as 2**levels."""
    definitions = ["query { viewer { ...F0 } }"]
    for index in range(levels):
        next_name = f"F{index + 1}"
        definitions.append(
            f"fragment F{index} on User {{ ...{next_name} ...{next_name} }}"
        )
    definitions.append(f"fragment F{levels} on User {{ id }}")
    return "\n".join(definitions)


def _build_deep_nested_dict(depth: int) -> dict[str, Any]:
    """Build an iteratively nested dictionary to test non-recursive depth checks."""
    current: dict[str, Any] = {"leaf": "value"}
    for _ in range(depth):
        current = {"child": current}
    return current


def _build_deep_nested_list(depth: int) -> list[Any]:
    """Build an iteratively nested list to test non-recursive list depth checks."""
    current: list[Any] = ["leaf"]
    for _ in range(depth):
        current = [current]
    return current


class TestValidatorConstructionAndPreParseStage:
    """Verify fail-closed validator init and Stage 1 query/variables bounds (INV-3, INV-6, G-3, G-5)."""

    def test_validator_rejects_partial_cost_estimator_configuration(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify supplying only cost_estimator or only max_query_cost raises ValueError."""

        def static_cost(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> int:
            """Return a constant cost score for configuration tests."""
            return 1

        with pytest.raises(ValueError):
            QueryValidator(default_catalog, cost_estimator=static_cost)

        with pytest.raises(ValueError):
            QueryValidator(default_catalog, limits=ValidationLimits(max_query_cost=10))

    @pytest.mark.parametrize(
        ("query_text", "max_query_bytes"),
        [
            ("", 1024),
            ("   \n\t  ", 1024),
            (None, 1024),
            (123, 1024),
            ("query { viewer { id } }", 10),
            ('query { user(id: "ééééé") { id } }', 34),
        ],
    )
    def test_stage_1_rejects_empty_non_string_or_oversized_queries(
        self,
        default_catalog: SchemaCatalog,
        query_text: Any,
        max_query_bytes: int,
    ) -> None:
        """Verify empty, non-string, and byte-oversized queries fail at Stage 1 with null hashes."""
        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_bytes=max_query_bytes),
        )
        result = validator.validate(query_text)
        assert result.valid is False
        assert result.document is None
        assert result.normalized_ast is None
        assert result.query_fingerprint is None
        assert result.errors[0].code == ErrorCode.QUERY_LIMIT_EXCEEDED
        assert result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

    def test_stage_1_accepts_exact_query_byte_boundary_and_shared_dag_variables(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify exact max_query_bytes, shared non-cyclic DAG variables, and JSON scalars pass."""
        query_text = (
            "query Find($a: SearchFilter, $b: SearchFilter, $flag: Boolean) "
            "{ first: search(filter: $a) { __typename } "
            "second: search(filter: $b) { __typename } "
            'user(id: "1", includeInactive: $flag) { id } }'
        )
        exact_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_bytes=len(query_text.encode("utf-8"))),
        )
        shared_tag = {"key": "shared", "values": ["x", "y"]}
        shared_filter = {"queryText": None, "limit": 5, "nestedTag": shared_tag}
        result = exact_validator.validate(
            query_text,
            variables={"a": shared_filter, "b": shared_filter, "flag": True},
        )
        assert result.valid is True
        assert result.document is not None

        float_catalog = SchemaCatalog.from_sdl(
            "type Query { score(count: Int, ratio: Float, enabled: Boolean, note: String): String }"
        )
        scalar_result = QueryValidator(float_catalog).validate(
            "query S($c: Int, $r: Float, $e: Boolean, $n: String) "
            "{ score(count: $c, ratio: $r, enabled: $e, note: $n) }",
            variables={"c": 7, "r": 1.25, "e": False, "n": None},
        )
        assert scalar_result.valid is True

    @pytest.mark.parametrize(
        "invalid_variables",
        [
            ["not", "a", "mapping"],
            "raw_string_variables",
            {1: "non_string_key"},
            {"nested": {2: "non_string_nested_key"}},
            {"score": float("nan")},
            {"score": float("inf")},
            {"score": float("-inf")},
            {"payload": object()},
        ],
    )
    def test_stage_1_rejects_invalid_variables_structures(
        self,
        default_validator: QueryValidator,
        invalid_variables: Any,
    ) -> None:
        """Verify non-mapping, non-string keys, NaN/inf, and unsupported objects fail Stage 1."""
        result = default_validator.validate(
            "query { viewer { id } }",
            variables=invalid_variables,
        )
        assert result.valid is False
        assert result.normalized_ast is None
        assert result.query_fingerprint is None
        assert result.errors[0].code == ErrorCode.VARIABLES_INVALID_STRUCTURE
        assert result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

    def test_stage_1_detects_cyclic_variables_iteratively(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify cyclic dictionaries and lists inside variables fail closed without RecursionError."""
        cyclic_dict: dict[str, Any] = {}
        cyclic_dict["self"] = cyclic_dict
        dict_result = default_validator.validate(
            "query { viewer { id } }", variables=cyclic_dict
        )
        assert dict_result.valid is False
        assert dict_result.errors[0].code == ErrorCode.VARIABLES_INVALID_STRUCTURE

        cyclic_list: list[Any] = []
        cyclic_list.append(cyclic_list)
        list_result = default_validator.validate(
            "query { viewer { id } }",
            variables={"items": cyclic_list},
        )
        assert list_result.valid is False
        assert list_result.errors[0].code == ErrorCode.VARIABLES_INVALID_STRUCTURE

    def test_stage_1_enforces_variables_depth_collection_and_byte_limits(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify iterative dict/list depth, wide dict/list length, byte limits, and exact passes."""
        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(
                max_variables_depth=4,
                max_variables_collection_len=5,
                max_variables_bytes=64,
            ),
        )
        for oversized_variables in (
            _build_deep_nested_dict(1200),
            {"nested": _build_deep_nested_list(10)},
            {"items": [1, 2, 3, 4, 5, 6]},
            {f"k{index}": index for index in range(6)},
            {"note": "é" * 40},
        ):
            failed_result = validator.validate(
                "query { viewer { id } }",
                variables=oversized_variables,
            )
            assert failed_result.valid is False
            assert failed_result.errors[0].code == ErrorCode.VARIABLES_LIMIT_EXCEEDED
            assert failed_result.normalized_ast is None

        exact_collection_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(
                max_variables_depth=4,
                max_variables_collection_len=5,
                max_variables_bytes=512,
            ),
        )
        at_limit_result = exact_collection_validator.validate(
            "query Find($tags: [String!]) { search(tags: $tags) { __typename } }",
            variables={"tags": ["t1", "t2", "t3", "t4", "t5"]},
        )
        assert at_limit_result.valid is True


class TestLexicalAndFragmentDagStages:
    """Verify Stages 2-5 parse limits, fragment integrity/cycles, and saturating DAG DP (INV-3, G-3)."""

    def test_stage_2_rejects_syntax_token_comment_and_recursion_failures(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify syntax errors, token floods, comment floods, and parser RecursionError."""
        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_tokens=10, max_query_comments=3),
        )

        syntax_result = validator.validate("query { viewer { id")
        assert syntax_result.valid is False
        assert syntax_result.errors[0].code == ErrorCode.QUERY_SYNTAX_ERROR
        assert syntax_result.normalized_ast is None

        token_result = validator.validate(
            "query { viewer { id name role bestFriend { id name role } } }"
        )
        assert token_result.valid is False
        assert token_result.errors[0].code == ErrorCode.QUERY_TOKEN_LIMIT_EXCEEDED

        comment_only_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_tokens=1000, max_query_comments=3),
        )
        comment_flood = "# c1\n# c2\n# c3\n# c4\nquery { viewer { id } }"
        comment_result = comment_only_validator.validate(comment_flood)
        assert comment_result.valid is False
        assert comment_result.errors[0].code == ErrorCode.QUERY_TOKEN_LIMIT_EXCEEDED

        tight_comment_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_tokens=8, max_query_comments=3),
        )
        at_comment_limit_result = tight_comment_validator.validate(
            "# c1\n# c2\n# c3\nquery { viewer { id } }"
        )
        assert at_comment_limit_result.valid is True
        over_comment_limit_result = tight_comment_validator.validate(comment_flood)
        assert over_comment_limit_result.valid is False
        assert (
            over_comment_limit_result.errors[0].code
            == ErrorCode.QUERY_TOKEN_LIMIT_EXCEEDED
        )

        wide_parse_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(
                max_query_bytes=100_000,
                max_query_tokens=50_000,
            ),
        )
        deep_selection = "query { " + "bestFriend { " * 1200 + "id" + " }" * 1200 + " }"
        recursion_result = wide_parse_validator.validate(deep_selection)
        assert recursion_result.valid is False
        assert recursion_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

    @pytest.mark.parametrize(
        ("query_text", "expected_code_name"),
        [
            (
                "fragment F on User { id } fragment F on User { name } query { viewer { ...F } }",
                "QUERY_FRAGMENT_ERROR",
            ),
            (
                "query { viewer { ...MissingFragment } }",
                "QUERY_FRAGMENT_ERROR",
            ),
            (
                "fragment Loop on User { ...Loop } query { viewer { ...Loop } }",
                "QUERY_FRAGMENT_CYCLE",
            ),
            (
                "fragment A on User { ...B } fragment B on User { ...A } query { viewer { id } }",
                "QUERY_FRAGMENT_CYCLE",
            ),
        ],
    )
    def test_stages_3_and_4_reject_fragment_integrity_and_cycles(
        self,
        default_validator: QueryValidator,
        query_text: str,
        expected_code_name: str,
    ) -> None:
        """Verify duplicate fragments, unknown spreads, and cycles fail before expansion."""
        result = default_validator.validate(query_text)
        assert result.valid is False
        assert result.normalized_ast is None
        assert result.query_fingerprint is None
        assert result.errors[0].code == getattr(ErrorCode, expected_code_name)
        assert result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

    def test_stage_5_enforces_depth_boundary_inline_nesting_and_unused_fragments(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify post-expansion depth covers exact boundaries, inline nesting, and unused fragments."""
        validator = QueryValidator(
            default_catalog, limits=ValidationLimits(max_depth=3)
        )

        at_limit_result = validator.validate("query { viewer { bestFriend { id } } }")
        assert at_limit_result.valid is True

        over_limit_result = validator.validate(
            "query { viewer { bestFriend { bestFriend { id } } } }"
        )
        assert over_limit_result.valid is False
        assert over_limit_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED
        assert over_limit_result.normalized_ast is None

        unused_deep_fragment = (
            "query { viewer { id } } "
            "fragment UnusedDeep on User { bestFriend { bestFriend { bestFriend { id } } } }"
        )
        unused_result = validator.validate(unused_deep_fragment)
        assert unused_result.valid is False
        assert unused_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

        inline_nested = "query { viewer { ... on User { bestFriend { ... { bestFriend { id } } } } } }"
        inline_result = validator.validate(inline_nested)
        assert inline_result.valid is False
        assert inline_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

        inline_only_deep = "query { viewer { ... { ... { ... { ... { id } } } } } }"
        inline_only_result = validator.validate(inline_only_deep)
        assert inline_only_result.valid is False
        assert inline_only_result.errors[0].code == ErrorCode.QUERY_DEPTH_LIMIT_EXCEEDED

    def test_stage_5_saturating_dag_dp_blocks_diamond_blowup_fragment_aliases_and_unused_bloat(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify diamond DAGs, fragment-amplified aliases, unused bloat, and exact boundaries."""
        exact_selection_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(
                max_depth=10,
                max_expanded_selections=6,
                max_aliases=4,
            ),
        )
        exact_alias_and_selection_result = exact_selection_validator.validate(
            "query { viewer { a1: id a2: id a3: id a4: id name } }"
        )
        assert exact_alias_and_selection_result.valid is True

        unused_selection_bloat = (
            "query { viewer { id } } "
            "fragment UnusedWide on User { id name role bestFriend { id name role } }"
        )
        unused_selection_result = exact_selection_validator.validate(
            unused_selection_bloat
        )
        assert unused_selection_result.valid is False
        assert (
            unused_selection_result.errors[0].code
            == ErrorCode.QUERY_COMPLEXITY_LIMIT_EXCEEDED
        )

        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(
                max_depth=10,
                max_expanded_selections=50,
                max_aliases=4,
            ),
        )
        diamond_result = validator.validate(_build_diamond_fragment_query(25))
        assert diamond_result.valid is False
        assert (
            diamond_result.errors[0].code == ErrorCode.QUERY_COMPLEXITY_LIMIT_EXCEEDED
        )
        assert diamond_result.normalized_ast is None

        alias_result = validator.validate(
            "query { viewer { a1: id a2: id a3: id a4: id a5: id } }"
        )
        assert alias_result.valid is False
        assert alias_result.errors[0].code == ErrorCode.QUERY_ALIAS_LIMIT_EXCEEDED
        assert alias_result.normalized_ast is None

        fragment_amplified_aliases = (
            "fragment TwoAliases on User { a1: id a2: name } "
            "query { viewer { ...TwoAliases ...TwoAliases ...TwoAliases } }"
        )
        amplified_alias_result = validator.validate(fragment_amplified_aliases)
        assert amplified_alias_result.valid is False
        assert (
            amplified_alias_result.errors[0].code
            == ErrorCode.QUERY_ALIAS_LIMIT_EXCEEDED
        )

        unused_alias_bloat = (
            "query { viewer { id } } "
            "fragment UnusedAliases on User { a1: id a2: id a3: id a4: id a5: id }"
        )
        unused_alias_result = validator.validate(unused_alias_bloat)
        assert unused_alias_result.valid is False
        assert (
            unused_alias_result.errors[0].code == ErrorCode.QUERY_ALIAS_LIMIT_EXCEEDED
        )

    def test_positive_controls_for_reused_fragments_inline_fragments_and_multi_operation_selection(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify valid named fragments, union/interface inline fragments, and multi-op selection."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(allow_mutations=True)
        )
        validator = QueryValidator(catalog)

        reused_fragment_result = validator.validate(
            "fragment UserBrief on User { id name } "
            "query { viewer { ...UserBrief bestFriend { ...UserBrief } } }"
        )
        assert reused_fragment_result.valid is True

        inline_union_and_interface_result = validator.validate(
            "query { "
            "... on Query { viewer { ... on Node { id } } } "
            "... { legacyStatus } "
            "search { __typename ... on User { name } ... on Organization { title } } "
            "}"
        )
        assert inline_union_and_interface_result.valid is True

        multi_operation_document = (
            "query ReadViewer { viewer { id } } "
            "mutation Rename($id: ID!, $name: String!) { renameUser(id: $id, displayName: $name) { id } }"
        )
        selected_query = validator.validate(
            multi_operation_document,
            operation_name="ReadViewer",
        )
        assert selected_query.valid is True
        assert selected_query.document is not None
        assert selected_query.document.operation_name == "ReadViewer"
        assert selected_query.document.operation_type == OperationType.QUERY

        selected_mutation = validator.validate(
            multi_operation_document,
            operation_name="Rename",
            variables={"id": "u-1", "name": "Ada"},
        )
        assert selected_mutation.valid is True
        assert selected_mutation.document is not None
        assert selected_mutation.document.operation_name == "Rename"
        assert selected_mutation.document.operation_type == OperationType.MUTATION


class TestPureAstPolicyAndDisambiguationStage:
    """Verify Stage 6 pure-AST gating runs before Stage 7-8 and blocks smuggling (INV-3, INV-4, G-4)."""

    @pytest.mark.parametrize(
        ("query_text", "allow_mutations", "allowed_types", "expected_code_name"),
        [
            (
                "mutation { nonExistentMutationField }",
                False,
                None,
                "MUTATION_DISABLED",
            ),
            (
                "subscription { nonExistentSubscriptionField }",
                True,
                None,
                "OPERATION_TYPE_FORBIDDEN",
            ),
            (
                "query { __schema { nonExistentMetaField } }",
                False,
                None,
                "INTROSPECTION_FORBIDDEN",
            ),
            (
                "mutation { nonExistentMutationField }",
                True,
                frozenset({"query"}),
                "OPERATION_TYPE_FORBIDDEN",
            ),
        ],
    )
    def test_stage_6_policy_precedes_cost_estimator_and_schema_validation(
        self,
        rich_sdl: str,
        query_text: str,
        allow_mutations: bool,
        allowed_types: frozenset[str] | None,
        expected_code_name: str,
    ) -> None:
        """Verify Stage 6 policy errors beat schema validation, skip cost_estimator, and set AST/hash."""
        estimator_calls: list[str | None] = []

        def tracking_estimator(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> int:
            """Record any invocation to verify Stage 6 short-circuits before Stage 7."""
            estimator_calls.append(operation_name)
            return 1

        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(allow_mutations=allow_mutations),
        )
        validator = QueryValidator(
            catalog,
            limits=ValidationLimits(max_query_cost=100),
            cost_estimator=tracking_estimator,
        )
        result = validator.validate(query_text, allowed_operation_types=allowed_types)
        assert result.valid is False
        assert result.document is None
        assert result.errors[0].code == getattr(ErrorCode, expected_code_name)
        assert result.errors[0].category == ErrorCategory.TERMINAL
        assert estimator_calls == []
        assert result.normalized_ast is not None and len(result.normalized_ast) > 0
        assert (
            result.query_fingerprint
            == hashlib.sha256(result.normalized_ast.encode("utf-8")).hexdigest()
        )

    @pytest.mark.parametrize(
        ("query_text", "operation_name"),
        [
            ("fragment OnlyFrag on User { id }", None),
            ("query FetchViewer { viewer { id } }", "WrongName"),
            ("{ viewer { id } }", "UnexpectedName"),
            ("query First { viewer { id } } query Second { legacyStatus }", None),
            ("query First { viewer { id } } query Second { legacyStatus }", "Missing"),
            ("query Dup { viewer { id } } query Dup { legacyStatus }", "Dup"),
        ],
    )
    def test_stage_6_rejects_missing_mismatched_or_ambiguous_operations(
        self,
        default_validator: QueryValidator,
        query_text: str,
        operation_name: str | None,
    ) -> None:
        """Verify single- and multi-operation disambiguation failures emit OPERATION_AMBIGUOUS."""
        result = default_validator.validate(query_text, operation_name=operation_name)
        assert result.valid is False
        assert result.errors[0].code == ErrorCode.OPERATION_AMBIGUOUS
        assert result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

    @pytest.mark.parametrize(
        (
            "allow_mutations",
            "query_text",
            "operation_name",
            "allowed_types",
            "expected_code_name",
        ),
        [
            (
                False,
                'query SafeRead { viewer { id } } mutation SmuggledWrite { deleteUser(id: "1") }',
                "SafeRead",
                None,
                "MUTATION_DISABLED",
            ),
            (
                True,
                'query SafeRead { viewer { id } } mutation SmuggledWrite { deleteUser(id: "1") }',
                "SafeRead",
                [graphql.OperationType.QUERY],
                "OPERATION_TYPE_FORBIDDEN",
            ),
            (
                True,
                'query SafeRead { viewer { id } } subscription SmuggledSub { userUpdated(id: "1") { id } }',
                "SafeRead",
                None,
                "OPERATION_TYPE_FORBIDDEN",
            ),
            (
                True,
                "query { viewer { id } }",
                None,
                frozenset({"mutation"}),
                "OPERATION_TYPE_FORBIDDEN",
            ),
            (
                True,
                'mutation DoWrite { deleteUser(id: "1") } query SmuggledRead { viewer { id } }',
                "DoWrite",
                frozenset({"mutation"}),
                "OPERATION_TYPE_FORBIDDEN",
            ),
        ],
    )
    def test_stage_6_rejects_smuggled_disallowed_operations_across_all_definitions(
        self,
        rich_sdl: str,
        allow_mutations: bool,
        query_text: str,
        operation_name: str | None,
        allowed_types: Any,
        expected_code_name: str,
    ) -> None:
        """Verify disallowed operations in selected or unselected definitions fail closed."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(allow_mutations=allow_mutations),
        )
        validator = QueryValidator(catalog)
        result = validator.validate(
            query_text,
            operation_name=operation_name,
            allowed_operation_types=allowed_types,
        )
        assert result.valid is False
        assert result.errors[0].code == getattr(ErrorCode, expected_code_name)

    def test_stage_6_rejects_privilege_widening_and_invalid_allowed_operation_types(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify allowed_operation_types cannot widen allow_mutations=False or accept empty/bad values."""
        read_only_validator = QueryValidator(
            SchemaCatalog.from_sdl(rich_sdl, policy=SchemaPolicy(allow_mutations=False))
        )
        widening_result = read_only_validator.validate(
            'mutation { deleteUser(id: "1") }',
            allowed_operation_types={OperationType.MUTATION},
        )
        assert widening_result.valid is False
        assert widening_result.errors[0].code in {
            ErrorCode.MUTATION_DISABLED,
            ErrorCode.OPERATION_TYPE_FORBIDDEN,
        }

        mutation_validator = QueryValidator(
            SchemaCatalog.from_sdl(rich_sdl, policy=SchemaPolicy(allow_mutations=True))
        )
        for bad_allowed in (frozenset(), {"subscription"}, {"unknown_operation"}):
            bad_result = mutation_validator.validate(
                "query { viewer { id } }",
                allowed_operation_types=bad_allowed,
            )
            assert bad_result.valid is False
            assert bad_result.errors[0].code == ErrorCode.OPERATION_TYPE_FORBIDDEN

    def test_stage_6_blocks_introspection_ast_wide_unless_opted_in(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify __schema/__type are blocked everywhere in AST by default while __typename passes."""
        default_validator = QueryValidator(SchemaCatalog.from_sdl(rich_sdl))

        for query_text in (
            'query { __type(name: "User") { name } }',
            "query Safe { viewer { id } } query Hidden { __schema { queryType { name } } }",
            "query { viewer { id } } fragment Sneaky on Query { __schema { queryType { name } } }",
        ):
            denied = default_validator.validate(
                query_text,
                operation_name="Safe" if "query Safe" in query_text else None,
            )
            assert denied.valid is False
            assert denied.errors[0].code == ErrorCode.INTROSPECTION_FORBIDDEN

        typename_result = default_validator.validate(
            "query { __typename viewer { __typename } }"
        )
        assert typename_result.valid is True

        opted_in_catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(allow_introspection_fields=True),
        )
        opted_in_validator = QueryValidator(opted_in_catalog)
        opted_in_result = opted_in_validator.validate(
            "query { __schema { queryType { name } } }"
        )
        assert opted_in_result.valid is True


class TestCostEstimatorAndSchemaValidationStages:
    """Verify Stages 7 and 8 static cost governance and bounded schema validation (INV-3, G-3)."""

    def test_stage_7_passes_read_only_variables_and_enforces_cost_threshold(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify cost_estimator receives read-only variables and blocks scores over max_query_cost."""
        observed_operation_names: list[str | None] = []

        def inspecting_estimator(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> float:
            """Verify variables cannot be mutated and return a deterministic score."""
            observed_operation_names.append(operation_name)
            with pytest.raises(TypeError):
                variables["injected"] = "forbidden"  # type: ignore[index]
            if "filter" in variables:
                with pytest.raises(TypeError):
                    variables["filter"]["queryText"] = "tampered"
            return 15.0

        passing_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_cost=15),
            cost_estimator=inspecting_estimator,
        )
        pass_result = passing_validator.validate(
            "query Find($filter: SearchFilter) { search(filter: $filter) { __typename } }",
            variables={"filter": {"queryText": "hello"}},
            operation_name="Find",
        )
        assert pass_result.valid is True
        assert observed_operation_names == ["Find"]

        strict_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_cost=10),
            cost_estimator=inspecting_estimator,
        )
        over_cost_result = strict_validator.validate("query { viewer { id } }")
        assert over_cost_result.valid is False
        assert over_cost_result.errors[0].code == ErrorCode.QUERY_COST_LIMIT_EXCEEDED
        assert over_cost_result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

        def zero_cost_estimator(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> int:
            """Return zero to confirm non-negative boundary score 0 is accepted."""
            return 0

        zero_cost_validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_cost=1),
            cost_estimator=zero_cost_estimator,
        )
        assert zero_cost_validator.validate("query { viewer { id } }").valid is True

    @pytest.mark.parametrize(
        "bad_return_value",
        [True, False, -1, -0.5, float("nan"), float("inf"), float("-inf")],
    )
    def test_stage_7_rejects_invalid_cost_estimator_return_values(
        self,
        default_catalog: SchemaCatalog,
        bad_return_value: Any,
    ) -> None:
        """Verify bool, negative, NaN, and infinite cost scores fail closed as COST_ESTIMATOR_FAILURE."""

        def broken_estimator(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> Any:
            """Return an invalid score value to test fail-closed handling."""
            return bad_return_value

        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_cost=100),
            cost_estimator=broken_estimator,
        )
        result = validator.validate("query { viewer { id } }")
        assert result.valid is False
        assert result.errors[0].code == ErrorCode.COST_ESTIMATOR_FAILURE
        assert result.errors[0].category == ErrorCategory.TERMINAL

    def test_stage_7_redacts_unhandled_cost_estimator_exception_text(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify estimator exceptions return COST_ESTIMATOR_FAILURE without leaking exception text."""

        def crashing_estimator(
            document: Any,
            schema: Any,
            variables: Mapping[str, Any],
            operation_name: str | None = None,
        ) -> int:
            """Raise an error containing a secret sentinel string."""
            raise RuntimeError("secret_internal_estimator_credential_42")

        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_query_cost=100),
            cost_estimator=crashing_estimator,
        )
        result = validator.validate("query { viewer { id } }")
        assert result.valid is False
        error = result.errors[0]
        assert error.code == ErrorCode.COST_ESTIMATOR_FAILURE
        assert error.category == ErrorCategory.TERMINAL
        assert (
            "secret_internal_estimator_credential_42"
            not in f"{error.message} {error.details}"
        )

    def test_stage_8_caps_schema_validation_errors(
        self, default_catalog: SchemaCatalog
    ) -> None:
        """Verify graphql-core schema validation errors respect ValidationLimits.max_validation_errors."""
        validator = QueryValidator(
            default_catalog,
            limits=ValidationLimits(max_validation_errors=2),
        )
        invalid_fields = " ".join(f"unknownField{index}" for index in range(8))
        result = validator.validate(f"query {{ {invalid_fields} }}")
        assert result.valid is False
        assert len(result.errors) in {2, 3}
        assert result.normalized_ast is not None
        assert result.query_fingerprint is not None
        assert all(
            error.code == ErrorCode.QUERY_SCHEMA_VALIDATION_ERROR
            for error in result.errors
        )
        assert all(
            error.category == ErrorCategory.AGENT_CORRECTABLE for error in result.errors
        )


class TestRootClosureAndVariablesTokenStages:
    """Verify Stages 9-10 root closure policy, variables coercion, and ValidatedDocument (INV-5, INV-6, INV-9)."""

    @pytest.mark.parametrize(
        ("query_text", "operation_name"),
        [
            ("query { secretReport }", None),
            ("query { harmless: secretReport }", None),
            ("fragment RootFrag on Query { secretReport } query { ...RootFrag }", None),
            (
                (
                    "fragment Inner on Query { secretReport } "
                    "fragment Outer on Query { ...Inner } query { ...Outer }"
                ),
                None,
            ),
            ("query { ... on Query { secretReport } }", None),
            ("query { ... { secretReport } }", None),
            ("query { ... { ... { secretReport } } }", None),
            ("query { ... on RootContract { secretReport } }", None),
            (
                "query Allowed { viewer { id } } query Smuggled { secretReport }",
                "Allowed",
            ),
        ],
    )
    def test_stage_9_enforces_root_closure_across_fragments_interfaces_and_operations(
        self,
        rich_sdl: str,
        query_text: str,
        operation_name: str | None,
    ) -> None:
        """Verify denylist-over-allowlist blocks root fields through every depth-0 fragment form."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                query_allowlist=frozenset({"viewer", "secretReport"}),
                query_denylist=frozenset({"secretReport"}),
            ),
        )
        validator = QueryValidator(catalog)
        result = validator.validate(query_text, operation_name=operation_name)
        assert result.valid is False
        assert result.errors[0].code == ErrorCode.OPERATION_POLICY_DENIED
        assert result.errors[0].category == ErrorCategory.TERMINAL

    @pytest.mark.parametrize(
        ("query_text", "operation_name"),
        [
            ('mutation { deleteUser(id: "1") }', None),
            ('mutation { harmless: deleteUser(id: "1") }', None),
            ("mutation { legacyReset }", None),
            (
                'fragment MutFrag on Mutation { deleteUser(id: "1") } mutation { ...MutFrag }',
                None,
            ),
            ('mutation { ... on Mutation { deleteUser(id: "1") } }', None),
            ('mutation { ... { deleteUser(id: "1") } }', None),
            (
                (
                    'mutation Allowed { renameUser(id: "1", displayName: "Ada") { id } } '
                    'mutation Smuggled { deleteUser(id: "1") }'
                ),
                "Allowed",
            ),
        ],
    )
    def test_stage_9_enforces_mutation_policy_and_fragments_when_enabled(
        self,
        rich_sdl: str,
        query_text: str,
        operation_name: str | None,
    ) -> None:
        """Verify mutation_denylist-over-mutation_allowlist covers fragments, aliases, and smuggling."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                mutation_allowlist=frozenset({"renameUser", "deleteUser"}),
                mutation_denylist=frozenset({"deleteUser"}),
            ),
        )
        validator = QueryValidator(catalog)

        permitted = validator.validate(
            'mutation { renameUser(id: "1", displayName: "Ada") { id } }'
        )
        assert permitted.valid is True

        denied = validator.validate(query_text, operation_name=operation_name)
        assert denied.valid is False
        assert denied.errors[0].code == ErrorCode.OPERATION_POLICY_DENIED
        assert denied.errors[0].category == ErrorCategory.TERMINAL

    def test_stage_9_empty_mutation_allowlist_and_custom_root_types_enforce_policy(
        self,
        rich_sdl: str,
        custom_root_sdl: str,
    ) -> None:
        """Verify empty mutation_allowlist and non-default RootQuery/RootMutation enforce closure."""
        empty_mutation_catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                mutation_allowlist=frozenset(),
            ),
        )
        empty_mutation_result = QueryValidator(empty_mutation_catalog).validate(
            'mutation { renameUser(id: "1", displayName: "Ada") { id } }'
        )
        assert empty_mutation_result.valid is False
        assert empty_mutation_result.errors[0].code == ErrorCode.OPERATION_POLICY_DENIED

        custom_catalog = SchemaCatalog.from_sdl(
            custom_root_sdl,
            policy=SchemaPolicy(
                allow_mutations=True,
                query_denylist=frozenset({"hiddenMetric"}),
                mutation_denylist=frozenset({"resetCounter"}),
            ),
        )
        custom_validator = QueryValidator(custom_catalog)
        assert custom_validator.validate("query { ping }").valid is True
        for denied_custom in (
            "query { hiddenMetric }",
            "fragment CustomQ on RootQuery { hiddenMetric } query { ...CustomQ }",
            "query { ... { hiddenMetric } }",
            "mutation { resetCounter }",
            "fragment CustomM on RootMutation { resetCounter } mutation { ...CustomM }",
        ):
            custom_result = custom_validator.validate(denied_custom)
            assert custom_result.valid is False
            assert custom_result.errors[0].code == ErrorCode.OPERATION_POLICY_DENIED

    def test_stage_9_empty_allowlist_denies_root_fields_but_exempts_typename_and_opted_in_meta(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify allowlist=frozenset() blocks normal fields while exempting __typename and opted-in meta."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(
                query_allowlist=frozenset(),
                allow_introspection_fields=True,
            ),
        )
        validator = QueryValidator(catalog)

        denied = validator.validate("query { viewer { id } }")
        assert denied.valid is False
        assert denied.errors[0].code == ErrorCode.OPERATION_POLICY_DENIED

        typename_pass = validator.validate("query { __typename }")
        assert typename_pass.valid is True

        introspection_pass = validator.validate(
            "query { __schema { queryType { name } } }"
        )
        assert introspection_pass.valid is True

    def test_stage_10_rejects_undeclared_variable_keys_and_redacts_coercion_errors(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify undeclared keys fail with VARIABLES_UNDECLARED_KEY and coercion redacts raw values."""
        undeclared_result = default_validator.validate(
            "query GetUser($id: ID!) { user(id: $id) { id } }",
            variables={"id": "user-1", "undeclaredExtra": "surprise"},
        )
        assert undeclared_result.valid is False
        assert undeclared_result.errors[0].code == ErrorCode.VARIABLES_UNDECLARED_KEY
        assert undeclared_result.errors[0].category == ErrorCategory.AGENT_CORRECTABLE

        undeclared_on_parameterless_result = default_validator.validate(
            "query { viewer { id } }",
            variables={"unexpectedKey": "value"},
        )
        assert undeclared_on_parameterless_result.valid is False
        assert (
            undeclared_on_parameterless_result.errors[0].code
            == ErrorCode.VARIABLES_UNDECLARED_KEY
        )

        coercion_result = default_validator.validate(
            "query Find($filter: SearchFilter!) { search(filter: $filter) { __typename } }",
            variables={"filter": {"limit": "SECRET_PII_NOT_AN_INT_999"}},
        )
        assert coercion_result.valid is False
        error = coercion_result.errors[0]
        assert error.code == ErrorCode.VARIABLES_COERCION_ERROR
        assert error.category == ErrorCategory.AGENT_CORRECTABLE
        rendered_error = f"{error.message} {error.details}"
        assert "SECRET_PII_NOT_AN_INT_999" not in rendered_error
        assert "filter" in rendered_error
        assert "SearchFilter" in rendered_error

        missing_required_result = default_validator.validate(
            "query GetUser($id: ID!) { user(id: $id) { id } }",
            variables={},
        )
        assert missing_required_result.valid is False
        missing_error = missing_required_result.errors[0]
        assert missing_error.code == ErrorCode.VARIABLES_COERCION_ERROR
        assert missing_error.category == ErrorCategory.AGENT_CORRECTABLE
        missing_rendered = f"{missing_error.message} {missing_error.details}"
        assert "id" in missing_rendered
        assert "ID" in missing_rendered

        omitted_variables_result = default_validator.validate(
            "query GetUser($id: ID!) { user(id: $id) { id } }",
        )
        assert omitted_variables_result.valid is False
        assert (
            omitted_variables_result.errors[0].code
            == ErrorCode.VARIABLES_COERCION_ERROR
        )

    @pytest.mark.parametrize(
        ("query_text", "variables", "expected_code_name"),
        [
            (
                "query { viewer { broken(",
                {"badValue": float("nan")},
                "VARIABLES_INVALID_STRUCTURE",
            ),
            (
                "query { unknownSchemaField }",
                {"undeclared": "value"},
                "QUERY_SCHEMA_VALIDATION_ERROR",
            ),
            (
                "query { secretReport }",
                {"undeclared": "value"},
                "OPERATION_POLICY_DENIED",
            ),
        ],
    )
    def test_variables_validation_preserves_two_stage_pipeline_ordering(
        self,
        rich_sdl: str,
        query_text: str,
        variables: Mapping[str, Any],
        expected_code_name: str,
    ) -> None:
        """Verify Stage 1 runs before Stage 2 and Stages 8-9 run before Stage 10 (INV-6)."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            policy=SchemaPolicy(query_denylist=frozenset({"secretReport"})),
        )
        result = QueryValidator(catalog).validate(query_text, variables=variables)
        assert result.valid is False
        assert result.errors[0].code == getattr(ErrorCode, expected_code_name)

    def test_stage_10_normalizes_ast_binds_fingerprints_and_populates_defaults(
        self,
        default_catalog: SchemaCatalog,
        default_validator: QueryValidator,
    ) -> None:
        """Verify ValidatedDocument binds fingerprints, populates defaults, and stays immutable."""
        variables: dict[str, Any] = {
            "filter": {
                "queryText": "hello",
                "nestedTag": {"key": "k1", "values": ["a", "b"]},
            }
        }
        result_one = default_validator.validate(
            "  # leading comment\nquery   Find($filter: SearchFilter) { search(filter: $filter) { __typename } } ",
            variables=variables,
            operation_name="Find",
        )
        result_two = default_validator.validate(
            "query Find($filter: SearchFilter) {\n  search(filter: $filter) {\n    __typename\n  }\n}",
            variables=variables,
            operation_name="Find",
        )
        assert result_one.valid is True
        assert result_one.errors == ()
        assert result_one.schema_fingerprint == default_catalog.schema_fingerprint
        assert result_one.document is not None
        assert result_two.document is not None

        document = result_one.document
        assert document.schema_fingerprint == default_catalog.schema_fingerprint
        assert document.policy_fingerprint == default_catalog.policy_fingerprint
        assert SHA256_HEX_PATTERN.match(document.limits_fingerprint)
        assert document.normalized_ast == result_one.normalized_ast
        assert document.normalized_ast == result_two.document.normalized_ast
        assert document.query_fingerprint == result_two.document.query_fingerprint
        assert (
            document.query_fingerprint
            == hashlib.sha256(document.normalized_ast.encode("utf-8")).hexdigest()
        )
        assert document.operation_name == "Find"
        assert document.operation_type == OperationType.QUERY
        assert document.allowed_operation_types == frozenset({OperationType.QUERY})
        assert document.coerced_variables["filter"]["limit"] == 10

        with pytest.raises((AttributeError, TypeError)):
            result_one.valid = False  # type: ignore[misc]
        with pytest.raises((AttributeError, TypeError)):
            document.operation_name = "tampered"  # type: ignore[misc]
        for attribute_name in dir(document):
            if not attribute_name.startswith("_"):
                assert not isinstance(
                    getattr(document, attribute_name), graphql.DocumentNode
                )

    def test_stage_10_recursively_freezes_coerced_variables_and_guards_factory(
        self,
        default_validator: QueryValidator,
    ) -> None:
        """Verify coerced_variables is recursively frozen and direct ValidatedDocument init fails."""
        caller_variables: dict[str, Any] = {
            "filter": {
                "queryText": "hello",
                "nestedTag": {"key": "k1", "values": ["a", "b"]},
            }
        }
        result = default_validator.validate(
            "query Find($filter: SearchFilter) { search(filter: $filter) { __typename } }",
            variables=caller_variables,
            operation_name="Find",
        )
        assert result.valid is True
        assert result.document is not None
        document = result.document

        caller_variables["filter"]["queryText"] = "mutated_by_caller"
        caller_variables["filter"]["nestedTag"]["values"].append("mutated")
        assert document.coerced_variables["filter"]["queryText"] == "hello"
        assert document.coerced_variables["filter"]["nestedTag"]["values"] == ("a", "b")

        with pytest.raises(TypeError):
            document.coerced_variables["filter"] = {}  # type: ignore[index]
        with pytest.raises(TypeError):
            document.coerced_variables["filter"]["queryText"] = "tampered"

        with pytest.raises((TypeError, ValueError, RuntimeError)) as factory_error:
            ValidatedDocument(
                normalized_ast=document.normalized_ast,
                query_fingerprint=document.query_fingerprint,
                operation_name=document.operation_name,
                operation_type=document.operation_type,
                coerced_variables=document.coerced_variables,
                schema_fingerprint=document.schema_fingerprint,
                policy_fingerprint=document.policy_fingerprint,
                limits_fingerprint=document.limits_fingerprint,
                allowed_operation_types=document.allowed_operation_types,
            )
        assert not isinstance(factory_error.value, NotImplementedError)

    def test_verify_document_accepts_match_and_rejects_fingerprint_mismatches(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify verify_document accepts matching validators and rejects schema/policy/limits drift."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(allow_mutations=True)
        )
        validator = QueryValidator(catalog, limits=ValidationLimits(max_depth=8))
        mutation_result = validator.validate('mutation { deleteUser(id: "1") }')
        assert mutation_result.valid is True
        assert mutation_result.document is not None
        document = mutation_result.document

        assert validator.verify_document(document) is None

        mismatched_validators = (
            QueryValidator(
                SchemaCatalog.from_sdl(
                    "type Query { ping: String } type Mutation { deleteUser(id: ID!): Boolean! }",
                    policy=SchemaPolicy(allow_mutations=True),
                ),
                limits=ValidationLimits(max_depth=8),
            ),
            QueryValidator(
                SchemaCatalog.from_sdl(
                    rich_sdl,
                    policy=SchemaPolicy(
                        allow_mutations=True,
                        mutation_denylist=frozenset({"legacyReset"}),
                    ),
                ),
                limits=ValidationLimits(max_depth=8),
            ),
            QueryValidator(catalog, limits=ValidationLimits(max_depth=5)),
        )
        for mismatched_validator in mismatched_validators:
            mismatch = mismatched_validator.verify_document(document)
            assert mismatch is not None
            assert mismatch.code == ErrorCode.VALIDATED_DOCUMENT_MISMATCH
            assert mismatch.category == ErrorCategory.TERMINAL

    def test_verify_document_rejects_narrowed_operation_types_and_forged_tokens(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify verify_document enforces narrowed allowed_operation_types and rejects forged tokens."""
        catalog = SchemaCatalog.from_sdl(
            rich_sdl, policy=SchemaPolicy(allow_mutations=True)
        )
        validator = QueryValidator(catalog)
        mutation_result = validator.validate('mutation { deleteUser(id: "1") }')
        assert mutation_result.valid is True
        assert mutation_result.document is not None

        narrowed_mismatch = validator.verify_document(
            mutation_result.document,
            allowed_operation_types={OperationType.QUERY},
        )
        assert narrowed_mismatch is not None
        assert narrowed_mismatch.code == ErrorCode.OPERATION_TYPE_FORBIDDEN

        forged_document = object.__new__(ValidatedDocument)
        forged_mismatch = validator.verify_document(forged_document)
        assert forged_mismatch is not None
        assert forged_mismatch.code == ErrorCode.VALIDATED_DOCUMENT_MISMATCH
