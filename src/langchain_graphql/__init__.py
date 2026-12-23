"""LangChain GraphQL framework: schema engine, pinned HTTP executor, toolkit, and LangGraph agent."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_graphql.gql_executor import (
        AuthHeaderProvider,
        EndpointConfig,
        ExecutionContext,
        ExecutionEnvelope,
        ExecutorLimits,
        GraphQLErrorItem,
        GraphQLExecutor,
        PreDispatchApprovalHook,
        TransportConfig,
    )
    from langchain_graphql.gql_toolkit import (
        ExecuteGraphQLQueryTool,
        GraphQLOperation,
        GraphQLToolkit,
        InspectGraphQLTypeTool,
        ListGraphQLOperationsTool,
        ValidateGraphQLQueryTool,
    )
    from langchain_graphql.planner_controller_agent import (
        AgentBudgetConfig,
        AgentResponse,
        CompiledGraphQLAgent,
        ExecutionTraceEntry,
        HandoffSummary,
        create_graphql_planner_agent,
        is_langgraph_available,
    )
    from langchain_graphql.schema_engine import (
        AuditEvent,
        AuditHook,
        CanonicalError,
        CatalogViewLimits,
        ErrorCategory,
        ErrorCode,
        OperationSummaryView,
        OperationType,
        QueryValidator,
        SchemaCatalog,
        SchemaEngineError,
        SchemaIngestionLimits,
        SchemaPolicy,
        ValidatedDocument,
        ValidationLimits,
        ValidationResult,
    )

__version__ = "1.0.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # schema_engine
    "AuditEvent": ("langchain_graphql.schema_engine", "AuditEvent"),
    "AuditHook": ("langchain_graphql.schema_engine", "AuditHook"),
    "CanonicalError": ("langchain_graphql.schema_engine", "CanonicalError"),
    "CatalogViewLimits": ("langchain_graphql.schema_engine", "CatalogViewLimits"),
    "ErrorCategory": ("langchain_graphql.schema_engine", "ErrorCategory"),
    "ErrorCode": ("langchain_graphql.schema_engine", "ErrorCode"),
    "OperationSummaryView": ("langchain_graphql.schema_engine", "OperationSummaryView"),
    "OperationType": ("langchain_graphql.schema_engine", "OperationType"),
    "QueryValidator": ("langchain_graphql.schema_engine", "QueryValidator"),
    "SchemaCatalog": ("langchain_graphql.schema_engine", "SchemaCatalog"),
    "SchemaEngineError": ("langchain_graphql.schema_engine", "SchemaEngineError"),
    "SchemaIngestionLimits": (
        "langchain_graphql.schema_engine",
        "SchemaIngestionLimits",
    ),
    "SchemaPolicy": ("langchain_graphql.schema_engine", "SchemaPolicy"),
    "ValidatedDocument": ("langchain_graphql.schema_engine", "ValidatedDocument"),
    "ValidationLimits": ("langchain_graphql.schema_engine", "ValidationLimits"),
    "ValidationResult": ("langchain_graphql.schema_engine", "ValidationResult"),
    # gql_executor
    "AuthHeaderProvider": ("langchain_graphql.gql_executor", "AuthHeaderProvider"),
    "EndpointConfig": ("langchain_graphql.gql_executor", "EndpointConfig"),
    "ExecutionContext": ("langchain_graphql.gql_executor", "ExecutionContext"),
    "ExecutionEnvelope": ("langchain_graphql.gql_executor", "ExecutionEnvelope"),
    "ExecutorLimits": ("langchain_graphql.gql_executor", "ExecutorLimits"),
    "GraphQLErrorItem": ("langchain_graphql.gql_executor", "GraphQLErrorItem"),
    "GraphQLExecutor": ("langchain_graphql.gql_executor", "GraphQLExecutor"),
    "PreDispatchApprovalHook": (
        "langchain_graphql.gql_executor",
        "PreDispatchApprovalHook",
    ),
    "TransportConfig": ("langchain_graphql.gql_executor", "TransportConfig"),
    # gql_toolkit
    "ExecuteGraphQLQueryTool": (
        "langchain_graphql.gql_toolkit",
        "ExecuteGraphQLQueryTool",
    ),
    "GraphQLOperation": ("langchain_graphql.gql_toolkit", "GraphQLOperation"),
    "GraphQLToolkit": ("langchain_graphql.gql_toolkit", "GraphQLToolkit"),
    "InspectGraphQLTypeTool": (
        "langchain_graphql.gql_toolkit",
        "InspectGraphQLTypeTool",
    ),
    "ListGraphQLOperationsTool": (
        "langchain_graphql.gql_toolkit",
        "ListGraphQLOperationsTool",
    ),
    "ValidateGraphQLQueryTool": (
        "langchain_graphql.gql_toolkit",
        "ValidateGraphQLQueryTool",
    ),
    # planner_controller_agent (optional [langgraph] extra)
    "AgentBudgetConfig": (
        "langchain_graphql.planner_controller_agent",
        "AgentBudgetConfig",
    ),
    "AgentResponse": ("langchain_graphql.planner_controller_agent", "AgentResponse"),
    "CompiledGraphQLAgent": (
        "langchain_graphql.planner_controller_agent",
        "CompiledGraphQLAgent",
    ),
    "ExecutionTraceEntry": (
        "langchain_graphql.planner_controller_agent",
        "ExecutionTraceEntry",
    ),
    "HandoffSummary": ("langchain_graphql.planner_controller_agent", "HandoffSummary"),
    "create_graphql_planner_agent": (
        "langchain_graphql.planner_controller_agent",
        "create_graphql_planner_agent",
    ),
    "is_langgraph_available": (
        "langchain_graphql.planner_controller_agent",
        "is_langgraph_available",
    ),
}

__all__ = [
    "AgentBudgetConfig",
    "AgentResponse",
    "AuditEvent",
    "AuditHook",
    "AuthHeaderProvider",
    "CanonicalError",
    "CatalogViewLimits",
    "CompiledGraphQLAgent",
    "EndpointConfig",
    "ErrorCategory",
    "ErrorCode",
    "ExecuteGraphQLQueryTool",
    "ExecutionContext",
    "ExecutionEnvelope",
    "ExecutionTraceEntry",
    "ExecutorLimits",
    "GraphQLErrorItem",
    "GraphQLExecutor",
    "GraphQLOperation",
    "GraphQLToolkit",
    "HandoffSummary",
    "InspectGraphQLTypeTool",
    "ListGraphQLOperationsTool",
    "OperationSummaryView",
    "OperationType",
    "PreDispatchApprovalHook",
    "QueryValidator",
    "SchemaCatalog",
    "SchemaEngineError",
    "SchemaIngestionLimits",
    "SchemaPolicy",
    "TransportConfig",
    "ValidateGraphQLQueryTool",
    "ValidatedDocument",
    "ValidationLimits",
    "ValidationResult",
    "__version__",
    "create_graphql_planner_agent",
    "is_langgraph_available",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level exports to preserve subsystem import isolation."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'langchain_graphql' has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
