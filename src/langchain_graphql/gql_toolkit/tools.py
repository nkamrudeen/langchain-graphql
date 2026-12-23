"""Structured LangChain BaseTool implementations for progressive discovery and execution."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from langchain_graphql.gql_executor.executor import GraphQLExecutor
from langchain_graphql.gql_executor.models import PreDispatchApprovalHook
from langchain_graphql.gql_toolkit._compat import (
    format_envelope_content_and_artifact,
    format_error_content_and_artifact,
    translate_runnable_config,
)
from langchain_graphql.schema_engine.errors import (
    ErrorCategory,
    ErrorCode,
    SchemaEngineError,
    make_canonical_error,
)
from langchain_graphql.schema_engine.models import OperationType


class ListOperationsInput(BaseModel):
    """Pydantic input schema for paginated root GraphQL query listing (zero URL/auth fields)."""

    model_config = ConfigDict(extra="forbid")

    operation_type: Literal["query", "all"] = Field(
        default="query",
        description="Filter read-only query operations ('query' or 'all').",
    )
    search: str | None = Field(
        default=None,
        description="Optional case-insensitive substring filter over operation names.",
    )
    offset: int = Field(default=0, ge=0, description="Pagination offset (>= 0).")
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum operations per page (1..200).",
    )


class InspectTypeInput(BaseModel):
    """Pydantic input schema for cycle-free depth-1 GraphQL type inspection."""

    model_config = ConfigDict(extra="forbid")

    type_name: str = Field(
        description="Exact GraphQL named type to inspect (object, input, enum, interface, union)."
    )
    field_filter: str | None = Field(
        default=None,
        description="Optional case-insensitive substring filter over fields or enum values.",
    )
    offset: int = Field(default=0, ge=0, description="Pagination offset (>= 0).")
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum members per page (1..200).",
    )


class ExecuteGraphQLInput(BaseModel):
    """Pydantic input schema for AST-validated GraphQL execution (zero URL/auth fields)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="GraphQL operation document string.")
    variables: dict[str, Any] | None = Field(
        default=None,
        description="Optional GraphQL variables mapping matching declared variables.",
    )
    operation_name: str | None = Field(
        default=None,
        description="Optional operation name when document defines multiple operations.",
    )


class ValidateGraphQLInput(BaseModel):
    """Pydantic input schema for optional offline dry-run GraphQL validation."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        description="GraphQL operation document string to validate offline."
    )
    variables: dict[str, Any] | None = Field(
        default=None,
        description="Optional GraphQL variables mapping to validate against the schema.",
    )
    operation_name: str | None = Field(
        default=None,
        description="Optional operation name to select.",
    )


class ListGraphQLOperationsTool(BaseTool):
    """Progressive read-only discovery tool listing permitted GraphQL root queries."""

    name: str = "list_operations"
    description: str = "List permitted read-only GraphQL root queries with optional search and pagination."
    args_schema: type[BaseModel] = ListOperationsInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    executor: GraphQLExecutor = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(
        self,
        operation_type: Literal["query", "all"] = "query",
        search: str | None = None,
        offset: int = 0,
        limit: int = 50,
        run_manager: CallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """List permitted GraphQL operations synchronously."""
        del run_manager
        _, config_err = translate_runnable_config(config)
        catalog = self.executor.catalog
        if config_err is not None:
            return format_error_content_and_artifact(
                config_err,
                schema_fingerprint=catalog.schema_fingerprint,
            )
        try:
            page = catalog.list_operations(
                operation_type=operation_type,
                search=search,
                offset=offset,
                limit=limit,
            )
        except SchemaEngineError as err:
            return format_error_content_and_artifact(
                err.error,
                schema_fingerprint=catalog.schema_fingerprint,
            )
        payload = {
            "ok": True,
            "untrusted_data": page.model_dump(mode="json"),
            "errors": [],
            "truncated": page.has_more,
        }
        artifact = {
            "ok": True,
            "schema_fingerprint": page.schema_fingerprint,
            "total": page.total,
            "offset": page.offset,
            "limit": page.limit,
            "has_more": page.has_more,
            "canonical_error_codes": [],
            "canonical_error_categories": [],
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False), artifact

    async def _arun(
        self,
        operation_type: Literal["query", "all"] = "query",
        search: str | None = None,
        offset: int = 0,
        limit: int = 50,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """List permitted GraphQL operations asynchronously."""
        del run_manager
        return await asyncio.to_thread(
            self._run,
            operation_type=operation_type,
            search=search,
            offset=offset,
            limit=limit,
            config=config,
        )


class InspectGraphQLTypeTool(BaseTool):
    """Cycle-free depth-1 GraphQL type inspection tool."""

    name: str = "inspect_type"
    description: str = "Inspect a GraphQL object, input, enum, interface, or union type at depth 1 without cyclic expansion."
    args_schema: type[BaseModel] = InspectTypeInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    executor: GraphQLExecutor = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(
        self,
        type_name: str,
        field_filter: str | None = None,
        offset: int = 0,
        limit: int = 50,
        run_manager: CallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Inspect a GraphQL named type at depth 1 synchronously."""
        del run_manager
        _, config_err = translate_runnable_config(config)
        catalog = self.executor.catalog
        if config_err is not None:
            return format_error_content_and_artifact(
                config_err,
                schema_fingerprint=catalog.schema_fingerprint,
            )
        try:
            view = catalog.inspect_type(
                type_name,
                field_filter=field_filter,
                offset=offset,
                limit=limit,
            )
        except SchemaEngineError as err:
            return format_error_content_and_artifact(
                err.error,
                schema_fingerprint=catalog.schema_fingerprint,
            )
        payload = {
            "ok": True,
            "untrusted_data": view.model_dump(mode="json"),
            "errors": [],
            "truncated": view.has_more,
        }
        artifact = {
            "ok": True,
            "schema_fingerprint": view.schema_fingerprint,
            "type_name": view.name,
            "kind": view.kind,
            "total_members": view.total_members,
            "has_more": view.has_more,
            "canonical_error_codes": [],
            "canonical_error_categories": [],
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False), artifact

    async def _arun(
        self,
        type_name: str,
        field_filter: str | None = None,
        offset: int = 0,
        limit: int = 50,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Inspect a GraphQL named type at depth 1 asynchronously."""
        del run_manager
        return await asyncio.to_thread(
            self._run,
            type_name=type_name,
            field_filter=field_filter,
            offset=offset,
            limit=limit,
            config=config,
        )


class ExecuteGraphQLQueryTool(BaseTool):
    """AST-validated read-only GraphQL query execution tool (strictly OperationType.QUERY)."""

    name: str = "execute_query"
    description: str = (
        "Validate and execute a read-only GraphQL query against the pinned endpoint. "
        "Mutations and subscriptions are strictly forbidden on this tool."
    )
    args_schema: type[BaseModel] = ExecuteGraphQLInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    executor: GraphQLExecutor = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Execute a read-only GraphQL query synchronously."""
        del run_manager
        ctx, config_err = translate_runnable_config(config)
        if config_err is not None:
            return format_error_content_and_artifact(
                config_err,
                schema_fingerprint=self.executor.catalog.schema_fingerprint,
            )
        envelope = self.executor.execute(
            query,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=frozenset({OperationType.QUERY}),
            execution_context=ctx,
        )
        return format_envelope_content_and_artifact(envelope)

    async def _arun(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Execute a read-only GraphQL query asynchronously."""
        del run_manager
        ctx, config_err = translate_runnable_config(config)
        if config_err is not None:
            return format_error_content_and_artifact(
                config_err,
                schema_fingerprint=self.executor.catalog.schema_fingerprint,
            )
        envelope = await self.executor.aexecute(
            query,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=frozenset({OperationType.QUERY}),
            execution_context=ctx,
        )
        return format_envelope_content_and_artifact(envelope)


class ExecuteGraphQLMutationTool(BaseTool):
    """Disabled in langchain-graphql v1.0 (read-only search/query release)."""

    name: str = "execute_mutation"
    description: str = (
        "Disabled in langchain-graphql v1.0 (read-only search/query release)."
    )
    args_schema: type[BaseModel] = ExecuteGraphQLInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    executor: GraphQLExecutor = Field(exclude=True)
    mutation_approval_callback: PreDispatchApprovalHook | None = Field(
        default=None,
        exclude=True,
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _reject_mutation_tool_in_v1(self) -> ExecuteGraphQLMutationTool:
        """Fail closed on construction because mutations are disabled in v1.0."""
        raise ValueError(
            "ExecuteGraphQLMutationTool is disabled in langchain-graphql v1.0 "
            "(read-only search/query release)."
        )

    def _run(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Unconditionally reject mutation execution in v1.0."""
        del query, variables, operation_name, run_manager, config
        return format_error_content_and_artifact(
            make_canonical_error(
                ErrorCode.MUTATION_DISABLED,
                ErrorCategory.TERMINAL,
                "GraphQL mutations are disabled in langchain-graphql v1.0 (read-only search/query release).",
            ),
            schema_fingerprint=self.executor.catalog.schema_fingerprint,
        )

    async def _arun(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Unconditionally reject async mutation execution in v1.0."""
        del query, variables, operation_name, run_manager, config
        return format_error_content_and_artifact(
            make_canonical_error(
                ErrorCode.MUTATION_DISABLED,
                ErrorCategory.TERMINAL,
                "GraphQL mutations are disabled in langchain-graphql v1.0 (read-only search/query release).",
            ),
            schema_fingerprint=self.executor.catalog.schema_fingerprint,
        )


class ValidateGraphQLQueryTool(BaseTool):
    """Optional offline dry-run GraphQL validation tool (omitted from default get_tools())."""

    name: str = "validate_query"
    description: str = "Validate a GraphQL document and variables offline against the loaded schema without executing it."
    args_schema: type[BaseModel] = ValidateGraphQLInput
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    executor: GraphQLExecutor = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Validate a GraphQL document offline synchronously."""
        del run_manager
        ctx, config_err = translate_runnable_config(config)
        if config_err is not None:
            return format_error_content_and_artifact(
                config_err,
                schema_fingerprint=self.executor.catalog.schema_fingerprint,
            )
        result = self.executor.validator.validate(
            query,
            variables=variables,
            operation_name=operation_name,
            correlation_id=ctx.correlation_id,
        )
        payload = {
            "ok": result.valid,
            "untrusted_data": {
                "valid": result.valid,
                "normalized_ast": result.normalized_ast,
                "query_fingerprint": result.query_fingerprint,
            },
            "errors": [err.model_dump(mode="json") for err in result.errors],
            "truncated": False,
        }
        artifact = {
            "ok": result.valid,
            "schema_fingerprint": result.schema_fingerprint,
            "query_fingerprint": result.query_fingerprint,
            "canonical_error_codes": [err.code for err in result.errors],
            "canonical_error_categories": [err.category for err in result.errors],
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False), artifact

    async def _arun(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        operation_name: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        *,
        config: RunnableConfig,
    ) -> tuple[str, dict[str, Any]]:
        """Validate a GraphQL document offline asynchronously."""
        del run_manager
        return await asyncio.to_thread(
            self._run,
            query=query,
            variables=variables,
            operation_name=operation_name,
            config=config,
        )
