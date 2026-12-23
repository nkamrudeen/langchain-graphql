"""Bounded offline SDL and introspection JSON ingestion into immutable GraphQL schemas."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from graphql import (
    DirectiveDefinitionNode,
    DocumentNode,
    EnumTypeDefinitionNode,
    EnumTypeExtensionNode,
    GraphQLError,
    GraphQLSchema,
    InputObjectTypeDefinitionNode,
    InputObjectTypeExtensionNode,
    InputValueDefinitionNode,
    InterfaceTypeDefinitionNode,
    InterfaceTypeExtensionNode,
    ListTypeNode,
    NonNullTypeNode,
    ObjectTypeDefinitionNode,
    ObjectTypeExtensionNode,
    ScalarTypeDefinitionNode,
    TypeNode,
    UnionTypeDefinitionNode,
    UnionTypeExtensionNode,
    build_ast_schema,
    build_client_schema,
    validate_schema,
)

from langchain_graphql.schema_engine._graphql_compat import (
    is_recursion_or_nesting_error,
    is_token_or_comment_limit_error,
    parse_document,
)
from langchain_graphql.schema_engine._json_guards import (
    scan_json_text_limits,
    validate_introspection_mapping_limits,
)
from langchain_graphql.schema_engine.errors import (
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import SchemaIngestionLimits

_FILE_READ_CHUNK_BYTES: int = 65_536

_SDL_NAMED_TYPE_NODES = (
    ScalarTypeDefinitionNode,
    ObjectTypeDefinitionNode,
    InterfaceTypeDefinitionNode,
    UnionTypeDefinitionNode,
    EnumTypeDefinitionNode,
    InputObjectTypeDefinitionNode,
)


def _limit_error(message: str) -> SchemaEngineError:
    """Build a terminal SCHEMA_LIMIT_EXCEEDED SchemaEngineError."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.SCHEMA_LIMIT_EXCEEDED,
            ErrorCategory.TERMINAL,
            message,
        )
    )


def _ingestion_error(message: str) -> SchemaEngineError:
    """Build a terminal SCHEMA_INGESTION_ERROR SchemaEngineError."""
    return SchemaEngineError(
        make_canonical_error(
            ErrorCode.SCHEMA_INGESTION_ERROR,
            ErrorCategory.TERMINAL,
            message,
        )
    )


def _reject_json_constant(constant: str) -> Any:
    """Fail closed on non-standard JSON constants (NaN, Infinity, -Infinity)."""
    del constant
    raise ValueError("Invalid JSON constant.")


def _decode_and_parse_introspection_json(
    payload: str | bytes | bytearray,
    limits: SchemaIngestionLimits,
) -> Mapping[str, Any]:
    """Validate UTF-8 byte bounds, scan JSON limits, and decode an introspection object."""
    if len(payload) > limits.max_schema_bytes:
        raise _limit_error("Introspection payload exceeded maximum byte size limit.")

    if isinstance(payload, (bytes, bytearray)):
        try:
            raw_text = bytes(payload).decode("utf-8")
        except UnicodeDecodeError as exception:
            raise _ingestion_error(
                "Introspection bytes payload is not valid UTF-8."
            ) from exception
    else:
        try:
            encoded_length = len(payload.encode("utf-8"))
        except UnicodeEncodeError as exception:
            raise _ingestion_error(
                "Introspection payload must be valid UTF-8 text."
            ) from exception
        if encoded_length > limits.max_schema_bytes:
            raise _limit_error(
                "Introspection payload exceeded maximum byte size limit."
            )
        raw_text = payload

    scan_json_text_limits(
        raw_text,
        max_depth=limits.max_json_depth,
        max_elements=limits.max_json_elements,
    )
    try:
        loaded = json.loads(raw_text, parse_constant=_reject_json_constant)
    except RecursionError as exception:
        raise _limit_error(
            "Introspection JSON parsing exceeded recursion bounds."
        ) from exception
    except (json.JSONDecodeError, ValueError) as exception:
        raise _ingestion_error(
            "Introspection payload is not valid JSON."
        ) from exception
    if not isinstance(loaded, Mapping):
        raise _ingestion_error("Introspection JSON root must be an object.")
    return loaded


def _ast_oftype_depth(type_node: TypeNode) -> int:
    """Iteratively compute the List/NonNull wrapper depth of a GraphQL TypeNode."""
    depth = 0
    current: TypeNode = type_node
    while isinstance(current, (ListTypeNode, NonNullTypeNode)):
        depth += 1
        current = current.type
    return depth


def _validate_sdl_arguments(
    arguments: Sequence[InputValueDefinitionNode],
    limits: SchemaIngestionLimits,
    *,
    owner_label: str,
) -> None:
    """Enforce argument count and ofType depth limits on SDL fields or directives."""
    if len(arguments) > limits.max_args_per_field:
        raise _limit_error(
            f"SDL {owner_label} exceeded maximum arguments-per-field limit."
        )
    for argument_node in arguments:
        if _ast_oftype_depth(argument_node.type) > limits.max_oftype_depth:
            raise _limit_error(
                f"SDL {owner_label} argument type exceeded maximum ofType depth."
            )


def _record_sdl_member_count(
    member_counts: dict[str, int],
    type_name: str,
    delta: int,
    limits: SchemaIngestionLimits,
    *,
    kind_label: str,
) -> None:
    """Accumulate SDL type member count across extensions and enforce max_fields_per_type."""
    member_counts[type_name] = member_counts.get(type_name, 0) + delta
    if member_counts[type_name] > limits.max_fields_per_type:
        raise _limit_error(f"SDL {kind_label} exceeded maximum fields-per-type limit.")


def _validate_sdl_ast_limits(
    document: DocumentNode,
    limits: SchemaIngestionLimits,
) -> None:
    """Enforce pre-materialization type, member, argument, and ofType bounds on SDL AST."""
    defined_types: set[str] = set()
    member_counts: dict[str, int] = {}

    for definition in document.definitions:
        if isinstance(definition, _SDL_NAMED_TYPE_NODES):
            defined_types.add(definition.name.value)
            if len(defined_types) > limits.max_types:
                raise _limit_error("SDL schema exceeded maximum type count limit.")

        if isinstance(
            definition,
            (
                ObjectTypeDefinitionNode,
                ObjectTypeExtensionNode,
                InterfaceTypeDefinitionNode,
                InterfaceTypeExtensionNode,
            ),
        ):
            fields = definition.fields or ()
            _record_sdl_member_count(
                member_counts,
                definition.name.value,
                len(fields),
                limits,
                kind_label="type",
            )
            for field_node in fields:
                if _ast_oftype_depth(field_node.type) > limits.max_oftype_depth:
                    raise _limit_error(
                        "SDL field return type exceeded maximum ofType depth."
                    )
                _validate_sdl_arguments(
                    field_node.arguments or (),
                    limits,
                    owner_label="field",
                )
        elif isinstance(
            definition,
            (InputObjectTypeDefinitionNode, InputObjectTypeExtensionNode),
        ):
            input_fields = definition.fields or ()
            _record_sdl_member_count(
                member_counts,
                definition.name.value,
                len(input_fields),
                limits,
                kind_label="input object",
            )
            for input_field in input_fields:
                if _ast_oftype_depth(input_field.type) > limits.max_oftype_depth:
                    raise _limit_error(
                        "SDL input field type exceeded maximum ofType depth."
                    )
        elif isinstance(definition, (EnumTypeDefinitionNode, EnumTypeExtensionNode)):
            _record_sdl_member_count(
                member_counts,
                definition.name.value,
                len(definition.values or ()),
                limits,
                kind_label="enum",
            )
        elif isinstance(definition, (UnionTypeDefinitionNode, UnionTypeExtensionNode)):
            _record_sdl_member_count(
                member_counts,
                definition.name.value,
                len(definition.types or ()),
                limits,
                kind_label="union",
            )
        elif isinstance(definition, DirectiveDefinitionNode):
            _validate_sdl_arguments(
                definition.arguments or (),
                limits,
                owner_label="directive",
            )


def ingest_sdl_schema(
    sdl: str,
    limits: SchemaIngestionLimits,
) -> GraphQLSchema:
    """Parse, bound-check, build, and validate a GraphQLSchema from an SDL string."""
    if not isinstance(sdl, str):
        raise _ingestion_error("GraphQL SDL input must be a string.")

    if len(sdl) > limits.max_schema_bytes:
        raise _limit_error("GraphQL SDL exceeded maximum byte size limit.")

    try:
        encoded_length = len(sdl.encode("utf-8"))
    except UnicodeEncodeError as exception:
        raise _ingestion_error("GraphQL SDL must be valid UTF-8 text.") from exception
    if encoded_length > limits.max_schema_bytes:
        raise _limit_error("GraphQL SDL exceeded maximum byte size limit.")

    try:
        document = parse_document(
            sdl,
            max_tokens=limits.max_schema_tokens,
            max_comments=limits.max_schema_comments,
            max_source_length=len(sdl),
        )
    except (RecursionError, GraphQLError, TypeError, ValueError) as exception:
        if is_recursion_or_nesting_error(exception):
            raise _limit_error(
                "GraphQL SDL nesting exceeded parser recursion bounds."
            ) from exception
        if isinstance(exception, GraphQLError) and is_token_or_comment_limit_error(
            exception
        ):
            raise _limit_error(
                "GraphQL SDL exceeded token or comment parser limits."
            ) from exception
        raise _ingestion_error("GraphQL SDL syntax is invalid.") from exception

    _validate_sdl_ast_limits(document, limits)

    try:
        schema = build_ast_schema(document)
        validation_errors = validate_schema(schema)
    except RecursionError as exception:
        raise _limit_error(
            "GraphQL SDL materialization exceeded recursion bounds."
        ) from exception
    except (GraphQLError, TypeError, ValueError) as exception:
        if is_recursion_or_nesting_error(exception):
            raise _limit_error(
                "GraphQL SDL materialization exceeded recursion bounds."
            ) from exception
        raise _ingestion_error(
            "GraphQL SDL could not build a valid schema."
        ) from exception

    if validation_errors:
        raise _ingestion_error("GraphQL SDL failed schema validation.")

    return schema


def read_sdl_file_bounded(
    path: str | Path,
    *,
    max_schema_bytes: int,
) -> str:
    """Read a trusted host SDL file with streaming byte bounds and redacted errors."""
    chunks: list[bytes] = []
    total_bytes = 0
    try:
        with Path(path).open("rb") as file_handle:
            while True:
                remaining = max_schema_bytes - total_bytes + 1
                read_size = min(_FILE_READ_CHUNK_BYTES, remaining)
                chunk = file_handle.read(read_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_schema_bytes:
                    raise _limit_error(
                        "GraphQL SDL file exceeded maximum byte size limit."
                    )
                chunks.append(chunk)
    except SchemaEngineError:
        raise
    except OSError as exception:
        raise _ingestion_error("Failed to read GraphQL SDL file.") from exception

    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exception:
        raise _ingestion_error(
            "GraphQL SDL file is not valid UTF-8 text."
        ) from exception


def _normalize_oftype_reference(
    type_reference: Any,
    *,
    max_oftype_depth: int,
) -> dict[str, Any]:
    """Iteratively validate ofType depth and normalize a GraphQL introspection TypeRef."""
    wrappers: list[tuple[str, str | None]] = []
    current: Any = type_reference
    depth = 0

    while True:
        if not isinstance(current, Mapping):
            raise _ingestion_error("Introspection type reference must be an object.")
        kind = current.get("kind")
        name = current.get("name")
        of_type = current.get("ofType")
        if not isinstance(kind, str):
            raise _ingestion_error("Introspection type reference missing string kind.")
        if kind in {"LIST", "NON_NULL"}:
            depth += 1
            if depth > max_oftype_depth:
                raise _limit_error(
                    "Introspection type reference exceeded maximum ofType depth."
                )
            wrappers.append((kind, name if isinstance(name, str) else None))
            current = of_type
            continue
        if not isinstance(name, str):
            raise _ingestion_error("Named introspection type reference missing name.")
        result: dict[str, Any] = {"kind": kind, "name": name, "ofType": None}
        break

    for wrapper_kind, wrapper_name in reversed(wrappers):
        result = {"kind": wrapper_kind, "name": wrapper_name, "ofType": result}
    return result


def _normalize_input_value(
    raw_value: Any,
    *,
    max_oftype_depth: int,
) -> dict[str, Any]:
    """Normalize a GraphQL introspection InputValue entry across 2018 and current specs."""
    if not isinstance(raw_value, Mapping):
        raise _ingestion_error("Introspection input value must be an object.")
    name = raw_value.get("name")
    if not isinstance(name, str):
        raise _ingestion_error("Introspection input value missing name.")
    normalized: dict[str, Any] = {
        "name": name,
        "description": raw_value.get("description"),
        "type": _normalize_oftype_reference(
            raw_value.get("type"),
            max_oftype_depth=max_oftype_depth,
        ),
        "defaultValue": raw_value.get("defaultValue"),
    }
    if "isDeprecated" in raw_value:
        normalized["isDeprecated"] = bool(raw_value.get("isDeprecated"))
    if "deprecationReason" in raw_value:
        normalized["deprecationReason"] = raw_value.get("deprecationReason")
    return normalized


def _normalize_named_reference_list(raw_list: Any) -> list[dict[str, Any]] | None:
    """Normalize an optional list of named GraphQL type references."""
    if raw_list is None:
        return None
    if not isinstance(raw_list, list):
        raise _ingestion_error("Introspection type reference list must be a list.")
    normalized_references: list[dict[str, Any]] = []
    for entry in raw_list:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            raise _ingestion_error("Introspection named type reference is invalid.")
        normalized_references.append(
            {
                "kind": entry.get("kind"),
                "name": entry["name"],
                "ofType": None,
            }
        )
    return normalized_references


def _normalize_object_or_interface_members(
    raw_type: Mapping[str, Any],
    kind: str,
    limits: SchemaIngestionLimits,
) -> dict[str, Any]:
    """Validate and normalize fields, interfaces, and possibleTypes for OBJECT/INTERFACE."""
    raw_fields = raw_type.get("fields")
    if raw_fields is None:
        raw_fields = []
    if not isinstance(raw_fields, list):
        raise _ingestion_error("Introspection type fields must be a list.")
    if len(raw_fields) > limits.max_fields_per_type:
        raise _limit_error("Introspection type exceeded maximum fields-per-type limit.")

    normalized_fields: list[dict[str, Any]] = []
    for raw_field in raw_fields:
        if not isinstance(raw_field, Mapping) or not isinstance(
            raw_field.get("name"), str
        ):
            raise _ingestion_error("Introspection field entry is invalid.")
        raw_arguments = raw_field.get("args") or []
        if not isinstance(raw_arguments, list):
            raise _ingestion_error("Introspection field args must be a list.")
        if len(raw_arguments) > limits.max_args_per_field:
            raise _limit_error(
                "Introspection field exceeded maximum arguments-per-field limit."
            )
        normalized_arguments = [
            _normalize_input_value(
                raw_argument,
                max_oftype_depth=limits.max_oftype_depth,
            )
            for raw_argument in raw_arguments
        ]
        normalized_fields.append(
            {
                "name": raw_field["name"],
                "description": raw_field.get("description"),
                "args": normalized_arguments,
                "type": _normalize_oftype_reference(
                    raw_field.get("type"),
                    max_oftype_depth=limits.max_oftype_depth,
                ),
                "isDeprecated": bool(raw_field.get("isDeprecated", False)),
                "deprecationReason": raw_field.get("deprecationReason"),
            }
        )

    members: dict[str, Any] = {
        "fields": normalized_fields,
        "interfaces": _normalize_named_reference_list(raw_type.get("interfaces")) or [],
    }
    if kind == "INTERFACE":
        raw_interface_possible = raw_type.get("possibleTypes")
        if (
            isinstance(raw_interface_possible, list)
            and len(raw_interface_possible) > limits.max_fields_per_type
        ):
            raise _limit_error(
                "Introspection interface exceeded maximum possibleTypes limit."
            )
        members["possibleTypes"] = _normalize_named_reference_list(
            raw_interface_possible
        )
    return members


def _normalize_input_object_members(
    raw_type: Mapping[str, Any],
    limits: SchemaIngestionLimits,
) -> dict[str, Any]:
    """Validate and normalize inputFields for an INPUT_OBJECT introspection type."""
    raw_input_fields = raw_type.get("inputFields")
    if raw_input_fields is None:
        raw_input_fields = []
    if not isinstance(raw_input_fields, list):
        raise _ingestion_error("Introspection inputFields must be a list.")
    if len(raw_input_fields) > limits.max_fields_per_type:
        raise _limit_error(
            "Introspection input object exceeded maximum fields-per-type limit."
        )
    return {
        "inputFields": [
            _normalize_input_value(
                raw_input_field,
                max_oftype_depth=limits.max_oftype_depth,
            )
            for raw_input_field in raw_input_fields
        ]
    }


def _normalize_enum_members(
    raw_type: Mapping[str, Any],
    limits: SchemaIngestionLimits,
) -> dict[str, Any]:
    """Validate and normalize enumValues for an ENUM introspection type."""
    raw_enum_values = raw_type.get("enumValues")
    if raw_enum_values is None:
        raw_enum_values = []
    if not isinstance(raw_enum_values, list):
        raise _ingestion_error("Introspection enumValues must be a list.")
    if len(raw_enum_values) > limits.max_fields_per_type:
        raise _limit_error("Introspection enum exceeded maximum fields-per-type limit.")

    normalized_enum_values: list[dict[str, Any]] = []
    for raw_enum in raw_enum_values:
        if not isinstance(raw_enum, Mapping) or not isinstance(
            raw_enum.get("name"), str
        ):
            raise _ingestion_error("Introspection enum value entry is invalid.")
        normalized_enum_values.append(
            {
                "name": raw_enum["name"],
                "description": raw_enum.get("description"),
                "isDeprecated": bool(raw_enum.get("isDeprecated", False)),
                "deprecationReason": raw_enum.get("deprecationReason"),
            }
        )
    return {"enumValues": normalized_enum_values}


def _normalize_union_members(
    raw_type: Mapping[str, Any],
    limits: SchemaIngestionLimits,
) -> dict[str, Any]:
    """Validate and normalize possibleTypes for a UNION introspection type."""
    raw_possible_types = raw_type.get("possibleTypes")
    if raw_possible_types is None:
        raw_possible_types = []
    if not isinstance(raw_possible_types, list):
        raise _ingestion_error("Introspection union possibleTypes must be a list.")
    if len(raw_possible_types) > limits.max_fields_per_type:
        raise _limit_error(
            "Introspection union exceeded maximum fields-per-type limit."
        )
    return {"possibleTypes": _normalize_named_reference_list(raw_possible_types) or []}


def _normalize_introspection_type(
    raw_type: Any,
    limits: SchemaIngestionLimits,
) -> dict[str, Any]:
    """Validate shape caps and normalize one introspection __Type dictionary."""
    if not isinstance(raw_type, Mapping):
        raise _ingestion_error("Introspection type entry must be an object.")
    kind = raw_type.get("kind")
    name = raw_type.get("name")
    if not isinstance(kind, str) or not isinstance(name, str):
        raise _ingestion_error("Introspection type entry missing kind or name.")

    normalized_type: dict[str, Any] = {
        "kind": kind,
        "name": name,
        "description": raw_type.get("description"),
    }
    if "specifiedByURL" in raw_type and raw_type.get("specifiedByURL") is not None:
        normalized_type["specifiedByURL"] = raw_type.get("specifiedByURL")

    if kind in {"OBJECT", "INTERFACE"}:
        normalized_type.update(
            _normalize_object_or_interface_members(raw_type, kind, limits)
        )
    elif kind == "INPUT_OBJECT":
        normalized_type.update(_normalize_input_object_members(raw_type, limits))
    elif kind == "ENUM":
        normalized_type.update(_normalize_enum_members(raw_type, limits))
    elif kind == "UNION":
        normalized_type.update(_normalize_union_members(raw_type, limits))

    return normalized_type


def _normalize_introspection_directives(
    raw_directives: Any,
    limits: SchemaIngestionLimits,
) -> list[dict[str, Any]]:
    """Validate and normalize introspection directives list."""
    if raw_directives is None:
        return []
    if not isinstance(raw_directives, list):
        raise _ingestion_error("Introspection directives must be a list.")
    normalized_directives: list[dict[str, Any]] = []
    for raw_directive in raw_directives:
        if not isinstance(raw_directive, Mapping) or not isinstance(
            raw_directive.get("name"), str
        ):
            raise _ingestion_error("Introspection directive entry is invalid.")
        raw_arguments = raw_directive.get("args") or []
        if not isinstance(raw_arguments, list):
            raise _ingestion_error("Introspection directive args must be a list.")
        if len(raw_arguments) > limits.max_args_per_field:
            raise _limit_error(
                "Introspection directive exceeded maximum arguments-per-field limit."
            )
        raw_locations = raw_directive.get("locations")
        if raw_locations is None:
            normalized_locations: list[str] = []
        elif isinstance(raw_locations, list) and all(
            isinstance(location, str) for location in raw_locations
        ):
            normalized_locations = list(raw_locations)
        else:
            raise _ingestion_error(
                "Introspection directive locations must be a list of strings."
            )
        normalized_directive: dict[str, Any] = {
            "name": raw_directive["name"],
            "description": raw_directive.get("description"),
            "locations": normalized_locations,
            "args": [
                _normalize_input_value(
                    raw_argument,
                    max_oftype_depth=limits.max_oftype_depth,
                )
                for raw_argument in raw_arguments
            ],
        }
        if "isRepeatable" in raw_directive:
            normalized_directive["isRepeatable"] = bool(
                raw_directive.get("isRepeatable")
            )
        normalized_directives.append(normalized_directive)
    return normalized_directives


def _normalize_root_type_reference(raw_reference: Any) -> dict[str, str] | None:
    """Normalize an optional queryType/mutationType/subscriptionType reference."""
    if raw_reference is None:
        return None
    if not isinstance(raw_reference, Mapping) or not isinstance(
        raw_reference.get("name"), str
    ):
        raise _ingestion_error("Introspection root type reference is invalid.")
    return {"name": raw_reference["name"]}


def ingest_introspection_schema(
    payload: Mapping[str, Any] | str | bytes,
    limits: SchemaIngestionLimits,
) -> GraphQLSchema:
    """Validate bounds, normalize, build, and validate a GraphQLSchema from introspection."""
    parsed_mapping: Mapping[str, Any]
    if isinstance(payload, (str, bytes, bytearray)):
        parsed_mapping = _decode_and_parse_introspection_json(payload, limits)
    elif isinstance(payload, Mapping):
        validate_introspection_mapping_limits(
            payload,
            max_bytes=limits.max_schema_bytes,
            max_depth=limits.max_json_depth,
            max_elements=limits.max_json_elements,
        )
        parsed_mapping = payload
    else:
        raise _ingestion_error(
            "Introspection payload must be a mapping, string, or bytes."
        )

    raw_schema: Any
    if "__schema" in parsed_mapping:
        raw_schema = parsed_mapping["__schema"]
    elif isinstance(parsed_mapping.get("data"), Mapping):
        raw_schema = parsed_mapping["data"].get("__schema")
    else:
        raise _ingestion_error("Introspection payload missing '__schema' object.")

    if not isinstance(raw_schema, Mapping):
        raise _ingestion_error("Introspection '__schema' entry must be an object.")

    raw_types = raw_schema.get("types")
    if not isinstance(raw_types, list):
        raise _ingestion_error("Introspection '__schema.types' must be a list.")
    if len(raw_types) > limits.max_types:
        raise _limit_error("Introspection schema exceeded maximum type count limit.")

    normalized_query: dict[str, Any] = {
        "__schema": {
            "description": raw_schema.get("description"),
            "queryType": _normalize_root_type_reference(raw_schema.get("queryType")),
            "mutationType": _normalize_root_type_reference(
                raw_schema.get("mutationType")
            ),
            "subscriptionType": _normalize_root_type_reference(
                raw_schema.get("subscriptionType")
            ),
            "types": [
                _normalize_introspection_type(raw_type, limits)
                for raw_type in raw_types
            ],
            "directives": _normalize_introspection_directives(
                raw_schema.get("directives"),
                limits,
            ),
        }
    }

    try:
        schema = build_client_schema(normalized_query)  # type: ignore[arg-type]
        validation_errors = validate_schema(schema)
    except RecursionError as exception:
        raise _limit_error(
            "Introspection schema materialization exceeded recursion bounds."
        ) from exception
    except (GraphQLError, TypeError, ValueError, KeyError) as exception:
        if is_recursion_or_nesting_error(exception):
            raise _limit_error(
                "Introspection schema materialization exceeded recursion bounds."
            ) from exception
        raise _ingestion_error(
            "Introspection payload could not build a valid GraphQL schema."
        ) from exception

    if validation_errors:
        raise _ingestion_error("Introspection payload failed schema validation.")

    return schema
