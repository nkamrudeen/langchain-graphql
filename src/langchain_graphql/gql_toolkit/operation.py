"""Per-operation GraphQLOperation extractor synthesizing typed LangChain StructuredTools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from graphql import (
    GraphQLEnumType,
    GraphQLInputType,
    GraphQLInterfaceType,
    GraphQLList,
    GraphQLNonNull,
    GraphQLObjectType,
    GraphQLScalarType,
    GraphQLSchema,
    GraphQLUnionType,
    OperationDefinitionNode,
    get_named_type,
    is_leaf_type,
    print_ast,
    type_from_ast,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from langchain_graphql.gql_executor.executor import GraphQLExecutor
from langchain_graphql.gql_toolkit._compat import (
    format_envelope_content_and_artifact,
    format_error_content_and_artifact,
    translate_runnable_config,
)
from langchain_graphql.schema_engine._graphql_compat import parse_document
from langchain_graphql.schema_engine.catalog import SchemaCatalog
from langchain_graphql.schema_engine.errors import ErrorCode
from langchain_graphql.schema_engine.models import OperationType, ValidationLimits
from langchain_graphql.schema_engine.validator import QueryValidator

_GRAPHQL_NAME_RE = re.compile(r"^[_A-Za-z][_0-9A-Za-z]*$")

_SCALAR_PYTHON_TYPES: dict[str, type[Any]] = {
    "Int": int,
    "Float": float,
    "String": str,
    "Boolean": bool,
    "ID": str,
}


def _graphql_input_type_to_python(
    gql_type: GraphQLInputType,
    *,
    seen_inputs: frozenset[str] = frozenset(),
) -> tuple[Any, bool]:
    """Convert a GraphQL input type into (python_annotation, is_required) cycle-safely."""
    if isinstance(gql_type, GraphQLNonNull):
        inner_type = _graphql_nullable_input_to_base_python(
            gql_type.of_type,
            seen_inputs=seen_inputs,
        )
        return inner_type, True

    base_type = _graphql_nullable_input_to_base_python(
        gql_type,
        seen_inputs=seen_inputs,
    )
    return base_type | None, False


def _graphql_nullable_input_to_base_python(
    gql_type: GraphQLInputType,
    *,
    seen_inputs: frozenset[str] = frozenset(),
) -> Any:
    """Resolve the non-null base Python/Pydantic annotation for a GraphQL input type."""
    if isinstance(gql_type, GraphQLNonNull):
        return _graphql_nullable_input_to_base_python(
            gql_type.of_type,
            seen_inputs=seen_inputs,
        )

    if isinstance(gql_type, GraphQLList):
        elem_type, _ = _graphql_input_type_to_python(
            gql_type.of_type,
            seen_inputs=seen_inputs,
        )
        return list[elem_type]  # type: ignore[valid-type]

    if isinstance(gql_type, GraphQLScalarType):
        return _SCALAR_PYTHON_TYPES.get(gql_type.name, Any)

    if isinstance(gql_type, GraphQLEnumType):
        return str

    # GraphQLInputObjectType (exhausts GraphQLInputType union)
    if gql_type.name in seen_inputs:
        return dict[str, Any]
    nested_seen = seen_inputs | {gql_type.name}
    fields: dict[str, Any] = {}
    for field_name, input_field in gql_type.fields.items():
        py_type, required = _graphql_input_type_to_python(
            input_field.type,
            seen_inputs=nested_seen,
        )
        if required:
            fields[field_name] = (py_type, Field(...))
        else:
            fields[field_name] = (py_type, Field(default=None))
    return create_model(
        f"GraphQLInput_{gql_type.name}",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _default_scalar_selection_set(
    schema: GraphQLSchema,
    field_name: str,
    operation_type: OperationType,
) -> str:
    """Build a bounded depth-1 scalar selection set for an object/interface return type."""
    root_type = (
        schema.query_type
        if operation_type == OperationType.QUERY
        else schema.mutation_type
    )
    if root_type is None or field_name not in root_type.fields:
        raise ValueError(
            f"Root {operation_type.value} field '{field_name}' does not exist in schema."
        )
    named_return = get_named_type(root_type.fields[field_name].type)
    if is_leaf_type(named_return):
        return ""
    if isinstance(named_return, (GraphQLObjectType, GraphQLInterfaceType)):
        leaf_fields = sorted(
            sub_name
            for sub_name, sub_field in named_return.fields.items()
            if is_leaf_type(get_named_type(sub_field.type))
        )
        if not leaf_fields:
            raise ValueError(
                f"Return type '{named_return.name}' has no direct scalar fields; "
                "provide an explicit selection_set."
            )
        return " ".join(leaf_fields)
    if isinstance(named_return, GraphQLUnionType):
        raise ValueError(
            f"Return type '{named_return.name}' is a GraphQL union; "
            "provide an explicit selection_set."
        )
    return ""


def _build_args_model_from_document(
    schema: GraphQLSchema,
    document_text: str,
    operation_name: str | None,
    model_name: str,
    *,
    limits: ValidationLimits,
) -> tuple[type[BaseModel], OperationType, str | None]:
    """Synthesize a strict Pydantic BaseModel from a pre-validated GraphQL document."""
    ast_doc = parse_document(
        document_text,
        max_tokens=limits.max_query_tokens,
        max_comments=limits.max_query_comments,
        max_source_length=limits.max_query_bytes,
    )
    op_defs = [
        defn
        for defn in ast_doc.definitions
        if isinstance(defn, OperationDefinitionNode)
    ]
    if not op_defs:
        raise ValueError("GraphQL document contains no operation definition.")

    selected: OperationDefinitionNode | None = None
    if operation_name is not None:
        for op in op_defs:
            if op.name is not None and op.name.value == operation_name:
                selected = op
                break
        if selected is None:
            raise ValueError(
                f"Operation '{operation_name}' was not found in GraphQL document."
            )
    elif len(op_defs) == 1:
        selected = op_defs[0]
    else:
        raise ValueError(
            "Multi-operation GraphQL document requires an explicit operation_name."
        )

    op_type_str = selected.operation.value
    if op_type_str == "query":
        resolved_op_type = OperationType.QUERY
    elif op_type_str == "mutation":
        raise ValueError(
            "GraphQL mutations are disabled in langchain-graphql v1.0 "
            "(read-only search/query release)."
        )
    else:
        raise ValueError(f"Unsupported GraphQL operation type '{op_type_str}'.")

    resolved_op_name = selected.name.value if selected.name is not None else None
    field_specs: dict[str, Any] = {}
    for var_def in selected.variable_definitions or ():
        var_name = var_def.variable.name.value
        gql_type = type_from_ast(schema, var_def.type)
        if gql_type is None:
            raise ValueError(
                f"Variable '${var_name}' references unknown GraphQL type '{print_ast(var_def.type)}'."
            )
        py_type, is_required = _graphql_input_type_to_python(gql_type)  # type: ignore[arg-type]
        has_ast_default = var_def.default_value is not None
        description = f"GraphQL variable '${var_name}' ({print_ast(var_def.type)})."
        if is_required and not has_ast_default:
            field_specs[var_name] = (py_type, Field(..., description=description))
        else:
            field_specs[var_name] = (
                py_type,
                Field(default=None, description=description),
            )

    args_model = create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **field_specs,
    )
    return args_model, resolved_op_type, resolved_op_name


@dataclass(frozen=True, slots=True)
class GraphQLOperation:
    """Bound GraphQL operation descriptor mirroring LangChain's APIOperation.

    Extracts a single GraphQL operation (from a document or root schema field)
    together with a synthesized Pydantic ``args_schema`` ready to wrap as a
    LangChain ``StructuredTool`` for ``llm.bind_tools([...])``.
    """

    name: str
    description: str
    document: str
    operation_name: str | None
    operation_type: OperationType
    args_schema: type[BaseModel]
    schema_fingerprint: str

    @classmethod
    def from_document(
        cls,
        catalog: SchemaCatalog,
        document: str,
        *,
        operation_name: str | None = None,
        name: str | None = None,
        description: str | None = None,
        validator: QueryValidator | None = None,
    ) -> GraphQLOperation:
        """Build a GraphQLOperation from an explicit GraphQL query document.

        Runs bounded single-pass ``QueryValidator`` checks before parsing AST
        variable definitions into a strict Pydantic ``args_schema``.
        """
        active_validator = (
            validator if validator is not None else QueryValidator(catalog)
        )
        verdict = active_validator.validate(
            document,
            operation_name=operation_name,
            allowed_operation_types={OperationType.QUERY},
        )
        non_variable_errors = [
            err
            for err in verdict.errors
            if err.code != ErrorCode.VARIABLES_COERCION_ERROR
        ]
        if non_variable_errors:
            if any(
                err.code == ErrorCode.MUTATION_DISABLED for err in non_variable_errors
            ):
                raise ValueError(
                    "GraphQL mutations are disabled in langchain-graphql v1.0 "
                    "(read-only search/query release)."
                )
            codes = ", ".join(err.code for err in non_variable_errors)
            raise ValueError(
                f"GraphQLOperation document failed schema/policy validation: {codes}"
            )

        schema = catalog._internal_schema()
        safe_model_name = f"GraphQLOpArgs_{name or operation_name or 'Operation'}"
        bounded_source = (
            verdict.normalized_ast if verdict.normalized_ast is not None else document
        )
        args_schema, op_type, resolved_op_name = _build_args_model_from_document(
            schema,
            bounded_source,
            operation_name,
            safe_model_name,
            limits=active_validator._limits,
        )

        tool_name = name or resolved_op_name or f"graphql_{op_type.value}"
        tool_desc = (
            description or f"Execute GraphQL {op_type.value} operation '{tool_name}'."
        )
        return cls(
            name=tool_name,
            description=tool_desc,
            document=bounded_source,
            operation_name=resolved_op_name,
            operation_type=op_type,
            args_schema=args_schema,
            schema_fingerprint=catalog.schema_fingerprint,
        )

    @classmethod
    def from_schema(
        cls,
        catalog: SchemaCatalog,
        field: str,
        *,
        operation_type: OperationType = OperationType.QUERY,
        selection_set: str | None = None,
        name: str | None = None,
        description: str | None = None,
        validator: QueryValidator | None = None,
    ) -> GraphQLOperation:
        """Extract a single permitted root query field from SchemaCatalog into a GraphQLOperation."""
        if operation_type == OperationType.MUTATION:
            raise ValueError(
                "GraphQL mutations are disabled in langchain-graphql v1.0 "
                "(read-only search/query release)."
            )
        if not catalog._is_root_field_allowed_by_policy(field, operation_type):
            raise ValueError(
                f"Root {operation_type.value} field '{field}' is denied by SchemaPolicy."
            )

        schema = catalog._internal_schema()
        root_type = (
            schema.query_type
            if operation_type == OperationType.QUERY
            else schema.mutation_type
        )
        if root_type is None or field not in root_type.fields:
            raise ValueError(
                f"Root {operation_type.value} field '{field}' was not found in schema."
            )
        gql_field = root_type.fields[field]

        resolved_selection = (
            selection_set.strip()
            if selection_set is not None
            else _default_scalar_selection_set(schema, field, operation_type)
        )
        if resolved_selection.startswith("{") and resolved_selection.endswith("}"):
            resolved_selection = resolved_selection[1:-1].strip()

        op_label = name or field
        if not _GRAPHQL_NAME_RE.match(op_label):
            raise ValueError(
                f"Operation name '{op_label}' must be a valid GraphQL identifier "
                "matching /^[_A-Za-z][_0-9A-Za-z]*$/."
            )
        var_decls: list[str] = []
        arg_bindings: list[str] = []
        for arg_name in sorted(gql_field.args):
            arg_obj = gql_field.args[arg_name]
            var_decls.append(f"${arg_name}: {arg_obj.type}")
            arg_bindings.append(f"{arg_name}: ${arg_name}")

        var_header = f"({', '.join(var_decls)})" if var_decls else ""
        arg_call = f"({', '.join(arg_bindings)})" if arg_bindings else ""
        selection_block = f" {{ {resolved_selection} }}" if resolved_selection else ""
        document = (
            f"{operation_type.value} {op_label}{var_header} {{\n"
            f"  {field}{arg_call}{selection_block}\n"
            f"}}"
        )
        tool_desc = description or f"Execute GraphQL {operation_type.value} '{field}'."
        return cls.from_document(
            catalog,
            document,
            operation_name=op_label,
            name=op_label,
            description=tool_desc,
            validator=validator,
        )

    def to_tool(
        self,
        executor: GraphQLExecutor,
    ) -> StructuredTool:
        """Wrap this bound read-only GraphQLOperation as a sync/async LangChain StructuredTool."""
        if executor.catalog.schema_fingerprint != self.schema_fingerprint:
            raise ValueError(
                "GraphQLOperation schema_fingerprint does not match executor.catalog."
            )
        if self.operation_type == OperationType.MUTATION:
            raise ValueError(
                "GraphQL mutations are disabled in langchain-graphql v1.0 "
                "(read-only search/query release)."
            )

        allowed_types = frozenset({OperationType.QUERY})
        op_document = self.document
        op_name = self.operation_name

        def _normalize_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
            cleaned: dict[str, Any] = {}
            for key, val in kwargs.items():
                if val is None:
                    continue
                if isinstance(val, BaseModel):
                    cleaned[key] = val.model_dump(exclude_none=True)
                else:
                    cleaned[key] = val
            return cleaned

        def _sync_exec(
            config: RunnableConfig,
            **kwargs: Any,
        ) -> tuple[str, dict[str, Any]]:
            ctx, config_err = translate_runnable_config(config)
            if config_err is not None:
                return format_error_content_and_artifact(
                    config_err,
                    schema_fingerprint=executor.catalog.schema_fingerprint,
                )
            variables = _normalize_kwargs(kwargs)
            envelope = executor.execute(
                op_document,
                variables=variables or None,
                operation_name=op_name,
                allowed_operation_types=allowed_types,
                execution_context=ctx,
            )
            return format_envelope_content_and_artifact(envelope)

        async def _async_exec(
            config: RunnableConfig,
            **kwargs: Any,
        ) -> tuple[str, dict[str, Any]]:
            ctx, config_err = translate_runnable_config(config)
            if config_err is not None:
                return format_error_content_and_artifact(
                    config_err,
                    schema_fingerprint=executor.catalog.schema_fingerprint,
                )
            variables = _normalize_kwargs(kwargs)
            envelope = await executor.aexecute(
                op_document,
                variables=variables or None,
                operation_name=op_name,
                allowed_operation_types=allowed_types,
                execution_context=ctx,
            )
            return format_envelope_content_and_artifact(envelope)

        return StructuredTool(
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
            func=_sync_exec,
            coroutine=_async_exec,
            response_format="content_and_artifact",
        )
