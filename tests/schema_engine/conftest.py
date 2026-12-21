"""Shared pytest fixtures for schema_engine offline unit test suites."""

from __future__ import annotations

import pytest

from langchain_graphql.schema_engine import (
    QueryValidator,
    SchemaCatalog,
    SchemaPolicy,
    ValidationLimits,
)
from tests.schema_engine.helpers import CUSTOM_ROOT_SCHEMA_SDL, RICH_SCHEMA_SDL


@pytest.fixture
def rich_sdl() -> str:
    """Provide a representative GraphQL SDL covering types, defaults, and metadata."""
    return RICH_SCHEMA_SDL


@pytest.fixture
def custom_root_sdl() -> str:
    """Provide a GraphQL SDL with non-default query, mutation, and subscription root names."""
    return CUSTOM_ROOT_SCHEMA_SDL


@pytest.fixture
def default_catalog() -> SchemaCatalog:
    """Build a SchemaCatalog from the rich SDL using default policy and limits."""
    return SchemaCatalog.from_sdl(RICH_SCHEMA_SDL)


@pytest.fixture
def mutation_enabled_catalog() -> SchemaCatalog:
    """Build a SchemaCatalog from the rich SDL with mutations permitted."""
    return SchemaCatalog.from_sdl(
        RICH_SCHEMA_SDL,
        policy=SchemaPolicy(allow_mutations=True),
    )


@pytest.fixture
def default_validator(default_catalog: SchemaCatalog) -> QueryValidator:
    """Build a QueryValidator bound to the default rich catalog."""
    return QueryValidator(default_catalog, limits=ValidationLimits())
