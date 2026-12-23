"""LangChain BaseToolkit mirroring OpenAPIToolkit with read-only GraphQL tools."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, StructuredTool
from pydantic import ConfigDict, Field, model_validator

from langchain_graphql.gql_executor.executor import GraphQLExecutor
from langchain_graphql.gql_toolkit.operation import GraphQLOperation
from langchain_graphql.gql_toolkit.tools import (
    ExecuteGraphQLQueryTool,
    InspectGraphQLTypeTool,
    ListGraphQLOperationsTool,
    ValidateGraphQLQueryTool,
)
from langchain_graphql.schema_engine.catalog import SchemaCatalog
from langchain_graphql.schema_engine.models import (
    OperationSummaryView,
    OperationType,
    ValidationResult,
)


class GraphQLToolkit(BaseToolkit):
    """LangChain BaseToolkit providing progressive GraphQL discovery and AST-gated read-only queries.

    Enforces single-source-of-truth catalog/policy ownership with ``GraphQLExecutor``.
    In version 1.0, GraphQL mutations are disabled; only read-only search/query
    discovery and execution tools are exposed.
    """

    executor: GraphQLExecutor
    catalog: SchemaCatalog | None = Field(default=None)
    include_validate_tool: bool = False

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _validate_single_source_of_truth_and_v1_policy(self) -> GraphQLToolkit:
        """Verify catalog identity parity and enforce read-only v1.0 policy."""
        if self.catalog is not None and (
            self.catalog.schema_fingerprint != self.executor.catalog.schema_fingerprint
            or self.catalog.policy_fingerprint
            != self.executor.catalog.policy_fingerprint
        ):
            raise ValueError(
                "Provided SchemaCatalog does not match executor.catalog "
                "(schema_fingerprint or policy_fingerprint mismatch)."
            )

        if self.executor.catalog.policy.allow_mutations:
            raise ValueError(
                "GraphQL mutations are disabled in langchain-graphql v1.0 "
                "(read-only search/query release)."
            )
        return self

    @property
    def allow_mutations(self) -> bool:
        """Return False unconditionally in v1.0 (mutations are disabled)."""
        return False

    @property
    def schema_fingerprint(self) -> str:
        """Return the active atomic catalog snapshot's schema_fingerprint."""
        return self.executor.catalog.schema_fingerprint

    def reduced_operation_summary(self) -> OperationSummaryView:
        """Return the byte-bounded reduced root operation summary for the Planner."""
        return self.executor.catalog.reduced_operation_summary()

    def validate_operation(
        self,
        query: str,
        *,
        variables: Mapping[str, Any] | None = None,
        operation_name: str | None = None,
        allowed_operation_types: Iterable[OperationType | str] | None = None,
        correlation_id: str | None = None,
    ) -> ValidationResult:
        """Run single-pass offline validation using the active executor validator snapshot."""
        return self.executor.validator.validate(
            query,
            variables=variables,
            operation_name=operation_name,
            allowed_operation_types=allowed_operation_types,
            correlation_id=correlation_id,
        )

    def get_discovery_tools(self) -> list[BaseTool]:
        """Return read-only progressive schema discovery tools."""
        return [
            ListGraphQLOperationsTool(executor=self.executor),
            InspectGraphQLTypeTool(executor=self.executor),
        ]

    def get_planner_tools(self) -> list[BaseTool]:
        """Return read-only discovery tools for the Planner (zero execution tools)."""
        return [ListGraphQLOperationsTool(executor=self.executor)]

    def get_execution_tools(self) -> list[BaseTool]:
        """Return AST-gated read-only query execution tools."""
        return [ExecuteGraphQLQueryTool(executor=self.executor)]

    def get_tools(self) -> list[BaseTool]:
        """Return the standard LangChain BaseToolkit tool list (read-only in v1.0)."""
        tools: list[BaseTool] = [
            *self.get_discovery_tools(),
            *self.get_execution_tools(),
        ]
        if self.include_validate_tool:
            tools.append(ValidateGraphQLQueryTool(executor=self.executor))
        return tools

    def operation_tool(
        self,
        field: str,
        *,
        operation_type: OperationType = OperationType.QUERY,
        selection_set: str | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> StructuredTool:
        """Build a per-operation typed read-only StructuredTool for llm.bind_tools([...])."""
        op = GraphQLOperation.from_schema(
            self.executor.catalog,
            field,
            operation_type=operation_type,
            selection_set=selection_set,
            name=name,
            description=description,
            validator=self.executor.validator,
        )
        return op.to_tool(self.executor)

    def document_tool(
        self,
        document: str,
        *,
        operation_name: str | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> StructuredTool:
        """Build a per-operation typed read-only StructuredTool from a GraphQL query document."""
        op = GraphQLOperation.from_document(
            self.executor.catalog,
            document,
            operation_name=operation_name,
            name=name,
            description=description,
            validator=self.executor.validator,
        )
        return op.to_tool(self.executor)
