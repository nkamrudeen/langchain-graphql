# Publishing Guide — `langchain-graphql` v1.0.0

This document provides step-by-step instructions to validate, build, smoke-test, and publish `langchain-graphql` **v1.0.0** (read-only GraphQL discovery & search/query release) to **TestPyPI** and **PyPI**.

---

## 1. Pre-Release Checklist

Before building release artifacts, verify the following items:

1. **Package Metadata (`pyproject.toml`):**
   * Confirm `version = "1.0.0"` in `pyproject.toml` matches `__version__ = "1.0.0"` in `src/langchain_graphql/__init__.py`.
   * *(Optional but recommended before first PyPI upload)* Add `authors` and `[project.urls]` (`Homepage`, `Repository`, `Issues`, `Documentation`) in `pyproject.toml`, and update the copyright holder in `LICENSE` if desired:
     ```toml
     authors = [{ name = "Your Name", email = "you@example.com" }]

     [project.urls]
     Homepage = "https://github.com/<your-org>/langchain-graphql"
     Repository = "https://github.com/<your-org>/langchain-graphql"
     Issues = "https://github.com/<your-org>/langchain-graphql/issues"
     ```
   * Verify the package name `langchain-graphql` is available on PyPI (or that you own the project on PyPI/TestPyPI). If taken, choose an available PyPI distribution name in `pyproject.toml` (`name = "..."`).

2. **Run Full Quality Gates:**
   ```bash
   # Unit & contract test suite
   pytest -q

   # Lint check
   ruff check src tests examples

   # Strict static type checking
   mypy src

   # Offline runnable examples
   PYTHONPATH=src python examples/petstore_planner_agent.py --offline
   PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline
   PYTHONPATH=src python examples/petstore_structured_tool.py --offline
   PYTHONPATH=src python examples/petstore_react_agent.py --offline
   ```

3. **Clean Working Tree:**
   ```bash
   git status
   ```
   Commit all v1.0 changes before tagging and building.

---

## 2. Build Distribution Artifacts (`sdist` + `wheel`)

Remove any stale build outputs, then build both the source distribution (`.tar.gz`) and pure-Python wheel (`py3-none-any.whl`).

### Using `uv` (Recommended)
```bash
rm -rf dist/
uv build
```

### Or using `python -m build`
```bash
rm -rf dist/
python -m build
```

You should see two files in `dist/`:
* `dist/langchain_graphql-1.0.0.tar.gz`
* `dist/langchain_graphql-1.0.0-py3-none-any.whl`

---

## 3. Validate Artifacts & Wheel Contents

### 3.1 Verify Package Metadata & Rendered README
```bash
twine check --strict dist/*
```
*(Install `twine` if not already installed: `pip install twine` or `uv tool run twine check --strict dist/*`.)*

### 3.2 Inspect Wheel Contents
Confirm the wheel contains `langchain_graphql/`, `py.typed`, and `dist-info/`, and **excludes** `docs/`, `examples/`, and `tests/`:

```bash
python -m zipfile -l dist/langchain_graphql-1.0.0-py3-none-any.whl
```

### 3.3 Smoke-Test Core-Only vs. `[langgraph]` Installation

Run in a clean temporary virtual environment to verify dependency isolation and v1.0 read-only enforcement:

```bash
# 1. Core-only install (no langgraph)
python -m venv /tmp/smoke-core
/tmp/smoke-core/bin/pip install dist/langchain_graphql-1.0.0-py3-none-any.whl
/tmp/smoke-core/bin/python -c "
import langchain_graphql
from pydantic import ValidationError
from langchain_graphql import SchemaCatalog, SchemaPolicy, GraphQLExecutor, GraphQLToolkit

assert langchain_graphql.__version__ == '1.0.0'
assert 'ExecuteGraphQLMutationTool' not in langchain_graphql.__all__

# Confirm mutations are unconditionally disabled in v1.0
try:
    SchemaPolicy(allow_mutations=True)
    raise AssertionError('Expected ValidationError')
except ValidationError:
    pass

# Confirm optional [langgraph] extra raises actionable ImportError when absent
from langchain_graphql.planner_controller_agent import is_langgraph_available
assert is_langgraph_available() is False
print('Core wheel smoke test PASSED')
"

# 2. Full install with [langgraph] extra
/tmp/smoke-core/bin/pip install "dist/langchain_graphql-1.0.0-py3-none-any.whl[langgraph]"
/tmp/smoke-core/bin/python -c "
from langchain_graphql.planner_controller_agent import is_langgraph_available
assert is_langgraph_available() is True
print('LangGraph extra smoke test PASSED')
"
```

*(On Windows PowerShell, replace `/tmp/smoke-core/bin/...` with `$env:TEMP\smoke-core\Scripts\...`.)*

---

## 4. Publish to TestPyPI First (Dry Run)

Always test the upload and installation flow on **TestPyPI** before publishing v1.0.0 to production PyPI.

1. Create a TestPyPI account at <https://test.pypi.org> and generate an API token (`pypi-...`).
2. Upload the built artifacts:

   **With `uv`:**
   ```bash
   uv publish --publish-url https://test.pypi.org/legacy/ --token "<YOUR_TESTPYPI_TOKEN>"
   ```

   **Or with `twine`:**
   ```bash
   twine upload --repository testpypi dist/*
   # Username: __token__
   # Password: <YOUR_TESTPYPI_TOKEN>
   ```

3. Verify installation from TestPyPI in a clean environment:
   ```bash
   pip install \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ \
     langchain-graphql==1.0.0
   ```

---

## 5. Publish v1.0.0 to Production PyPI

### Option A: Manual Upload (API Token)

1. Generate a PyPI API token at <https://pypi.org/manage/account/token/>.
2. Upload `dist/*`:

   **With `uv`:**
   ```bash
   uv publish --token "<YOUR_PYPI_TOKEN>"
   ```

   **Or with `twine`:**
   ```bash
   twine upload dist/*
   # Username: __token__
   # Password: <YOUR_PYPI_TOKEN>
   ```

### Option B: Automated GitHub Actions + PyPI Trusted Publishing (Recommended for Production)

The GitHub Actions workflow is already configured at [`.github/workflows/publish.yml`](.github/workflows/publish.yml). Trusted Publishing uses OIDC so you never store long-lived PyPI tokens in GitHub Secrets.

1. **Register Trusted Publisher on PyPI** (<https://pypi.org/manage/account/publishing/> — add a **Pending Publisher** before the first release):
   * **PyPI Project Name:** `langchain-graphql`
   * **Owner:** `nkamrudeen`
   * **Repository name:** `langchain-graphql`
   * **Workflow name:** `publish.yml`
   * **Environment name:** `pypi`
2. *(Optional — for TestPyPI dry runs)* Register the same Pending Publisher on **TestPyPI** (<https://test.pypi.org/manage/account/publishing/>) with **Environment name:** `testpypi`.
3. **Create GitHub Environments** in `https://github.com/nkamrudeen/langchain-graphql/settings/environments`:
   * Create environment `pypi` (recommended: add yourself under *Required reviewers* and restrict deployment branches/tags).
   * *(Optional)* Create environment `testpypi` for manual TestPyPI dry runs via **Actions → Publish to PyPI → Run workflow → `target: testpypi`**.
4. **Publish v1.0.0:** Push the `v1.0.0` tag and create a GitHub Release (Section 6). Publishing the GitHub Release automatically runs `build-and-verify` (tests, `ruff`, `mypy`, offline examples, `uv build`, `twine check --strict`, and core/`[langgraph]` wheel smoke tests) and uploads `dist/` to PyPI with PEP 740 attestations.

---

## 6. Tag the Release & Verify Post-Publish

1. Create and push the annotated Git tag:
   ```bash
   git tag -a v1.0.0 -m "Release v1.0.0: read-only GraphQL schema engine, executor, toolkit, and LangGraph agent"
   git push origin v1.0.0
   ```
2. Create a GitHub Release for `v1.0.0` (if using Option B, publishing the GitHub Release automatically triggers the PyPI upload workflow).
3. Verify live PyPI installation in a fresh environment:
   ```bash
   pip install "langchain-graphql[langgraph]==1.0.0"
   python -c "import langchain_graphql; print(langchain_graphql.__version__)"
   ```

---

## 7. Release Notes Template (v1.0.0)

```markdown
## langchain-graphql v1.0.0

Initial production release providing read-only GraphQL discovery and query/search capabilities for LangChain (`langchain-core`) and LangGraph agents.

### Highlights
- **Read-Only Search & Query Scope (v1.0):** All GraphQL mutation and subscription capabilities are disabled across all layers (`SchemaPolicy(allow_mutations=True)` raises a `ValidationError`; `mutation` documents fail closed offline with `MUTATION_DISABLED`).
- **Offline `schema_engine`:** Immutable `SchemaCatalog` snapshots from SDL/files/introspection JSON, cycle-free depth-1 navigation, and 10-stage AST/variables `QueryValidator`.
- **Pinned `gql_executor`:** Sync/async `httpx` transport, live introspection with 2018-spec fallback and atomic refresh, credential redaction, dual raw/decompressed stream caps, and iterative JSON pruning.
- **`gql_toolkit`:** `GraphQLToolkit(BaseToolkit)` (`list_operations`, `inspect_type`, `execute_query`, optional `validate_query`) plus `operation_tool(...)` / `document_tool(...)` typed `StructuredTool` builders.
- **Optional `planner_controller_agent` (`[langgraph]` extra):** Two-role LangGraph Planner + Controller workflow with untrusted-data isolation, state compaction, and non-bypassable execution budgets.
```
