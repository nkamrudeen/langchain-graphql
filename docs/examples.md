# Runnable Examples

All example scripts live in the [`examples/`](https://github.com/nkamrudeen/langchain-graphql/tree/main/examples) directory of the repository.

---

## Offline Examples (Zero API Keys or Network Required)

These four scripts use an in-process `graphql-core` mock transport and deterministic fake chat models so you can run them immediately after cloning the repository:

| Script | Demonstrates | Command |
| :--- | :--- | :--- |
| [`petstore_planner_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_planner_agent.py) | `SchemaCatalog.from_sdl_file` + `GraphQLExecutor` + `GraphQLToolkit` + `operation_tool` + `create_graphql_planner_agent` | `PYTHONPATH=src python examples/petstore_planner_agent.py --offline` |
| [`petstore_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_document_tool_agent.py) | Custom user-authored GraphQL query document bound via `toolkit.document_tool(...)` + `create_graphql_planner_agent` | `PYTHONPATH=src python examples/petstore_document_tool_agent.py --offline` |
| [`petstore_structured_tool.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_structured_tool.py) | Low-level `schema_engine` validation + manual `StructuredTool` wiring | `PYTHONPATH=src python examples/petstore_structured_tool.py --offline` |
| [`petstore_react_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_react_agent.py) | Low-level `schema_engine` progressive discovery + LangGraph `create_react_agent` | `PYTHONPATH=src python examples/petstore_react_agent.py --offline` |

*(Each of the four scripts also accepts `--live` when `OPENAI_API_KEY` and `langchain-openai` are configured.)*

---

## Live GraphQL API Examples

These scripts connect to the public read-only **Countries GraphQL API** (`https://countries.trevorblades.com/graphql`) or a configured Petstore endpoint:

| Script | Demonstrates | Command |
| :--- | :--- | :--- |
| [`countries_langgraph_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_langgraph_agent.py) | Parent LangGraph `StateGraph` workflow embedding `create_graphql_planner_agent` as a node | `python examples/countries_langgraph_agent.py` |
| [`countries_introspection_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_introspection_agent.py) | Live introspection (`GraphQLExecutor.from_introspection`) + dynamic Planner/Controller agent | `PYTHONPATH=src python examples/countries_introspection_agent.py` |
| [`countries_operation_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_operation_tool_agent.py) | Live Countries API + `toolkit.operation_tool("country", ...)` + Planner/Controller agent | `PYTHONPATH=src python examples/countries_operation_tool_agent.py` |
| [`countries_document_tool_agent.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/countries_document_tool_agent.py) | Live Countries API + custom query document via `toolkit.document_tool(...)` + Planner/Controller agent | `PYTHONPATH=src python examples/countries_document_tool_agent.py` |
| [`petstore_quickstart.py`](https://github.com/nkamrudeen/langchain-graphql/blob/main/examples/petstore_quickstart.py) | Minimal Petstore SDL quickstart (`operation_tool` + Planner/Controller agent) | `PYTHONPATH=src python examples/petstore_quickstart.py` |

!!! tip "Running Live Countries Examples"
    Install Anthropic's LangChain provider and export your API key:
    ```bash
    pip install "langchain-graphql[langgraph]" langchain-anthropic
    export ANTHROPIC_API_KEY="your-key"
    python examples/countries_introspection_agent.py
    ```
