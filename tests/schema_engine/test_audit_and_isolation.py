"""Unit tests for credential-free audit hooks, fail-closed containment, and offline isolation."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from langchain_graphql.schema_engine import (
    AuditEvent,
    ErrorCategory,
    ErrorCode,
    QueryValidator,
    SchemaCatalog,
    SchemaEngineError,
)
from tests.schema_engine.helpers import build_introspection_payload

SRC_ROOT = str(Path(__file__).resolve().parents[2] / "src")


def _run_isolated_python(
    script: str, *, hash_seed: str = "0"
) -> subprocess.CompletedProcess[str]:
    """Run a short Python snippet in a clean subprocess with src/ on PYTHONPATH."""
    environment = dict(os.environ)
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        f"{SRC_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else SRC_ROOT
    )
    environment["PYTHONHASHSEED"] = hash_seed
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=20,
    )


class TestAuditEventEmissionsAndRedaction:
    """Verify AuditEvent payloads and strict redaction of secrets, paths, and exceptions (G-6)."""

    def test_ingestion_emits_schema_loaded_and_schema_ingestion_failed_events(
        self,
        tmp_path: Path,
        rich_sdl: str,
    ) -> None:
        """Verify schema ingestion emits UTC AuditEvents and redacts OS paths on file errors."""
        recorded_events: list[AuditEvent] = []

        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            audit_hook=recorded_events.append,
            correlation_id="corr-load-1",
        )
        assert len(recorded_events) == 1
        loaded_event = recorded_events[0]
        assert loaded_event.event_type == "schema_loaded"
        assert loaded_event.correlation_id == "corr-load-1"
        assert loaded_event.schema_fingerprint == catalog.schema_fingerprint
        assert loaded_event.error_codes == ()
        assert loaded_event.timestamp_utc.utcoffset() == timedelta(0)

        missing_file = tmp_path / "host_secret_dir_77" / "missing_file_77.graphql"
        with pytest.raises(SchemaEngineError):
            SchemaCatalog.from_sdl_file(
                missing_file,
                audit_hook=recorded_events.append,
                correlation_id="corr-fail-1",
            )
        assert len(recorded_events) == 2
        failed_event = recorded_events[1]
        assert failed_event.event_type == "schema_ingestion_failed"
        assert failed_event.correlation_id == "corr-fail-1"
        assert ErrorCode.SCHEMA_INGESTION_ERROR in failed_event.error_codes
        serialized = failed_event.model_dump_json()
        assert "host_secret_dir_77" not in serialized
        assert "missing_file_77.graphql" not in serialized

    def test_validation_emits_audit_events_without_leaking_raw_variables(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify validation_passed and validation_denied AuditEvents exclude raw variables values."""
        recorded_events: list[AuditEvent] = []
        validator = QueryValidator(default_catalog, audit_hook=recorded_events.append)

        pass_result = validator.validate(
            "query Lookup($id: ID!) { user(id: $id) { id } }",
            variables={"id": "SECRET_TOKEN_VALUE_PASS_123"},
            operation_name="Lookup",
            correlation_id="corr-val-pass",
        )
        assert pass_result.valid is True
        assert pass_result.document is not None

        deny_result = validator.validate(
            "query Find($filter: SearchFilter!) { search(filter: $filter) { __typename } }",
            variables={"filter": {"limit": "SECRET_TOKEN_VALUE_DENY_456"}},
            operation_name="Find",
            correlation_id="corr-val-deny",
        )
        assert deny_result.valid is False

        assert len(recorded_events) == 2
        passed_event, denied_event = recorded_events

        assert passed_event.event_type == "validation_passed"
        assert passed_event.correlation_id == "corr-val-pass"
        assert passed_event.schema_fingerprint == default_catalog.schema_fingerprint
        assert passed_event.operation_name == "Lookup"
        assert passed_event.operation_type == "query"
        assert passed_event.query_fingerprint == pass_result.document.query_fingerprint
        assert passed_event.error_codes == ()
        assert "SECRET_TOKEN_VALUE_PASS_123" not in passed_event.model_dump_json()

        assert denied_event.event_type == "validation_denied"
        assert denied_event.correlation_id == "corr-val-deny"
        assert ErrorCode.VARIABLES_COERCION_ERROR in denied_event.error_codes
        assert "SECRET_TOKEN_VALUE_DENY_456" not in denied_event.model_dump_json()

    def test_early_stage_rejections_emit_validation_denied_with_null_ast_fields(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify Stage 1-5 denials emit validation_denied with null query/operation metadata."""
        recorded_events: list[AuditEvent] = []
        validator = QueryValidator(default_catalog, audit_hook=recorded_events.append)

        stage_1_result = validator.validate(
            "query { viewer { id } }",
            variables={"secret": "SECRET_STAGE1_VALUE_789", "bad": float("nan")},
            correlation_id="corr-stage1",
        )
        assert stage_1_result.valid is False

        stage_2_result = validator.validate(
            "query { viewer { broken(",
            variables={"secret": "SECRET_STAGE2_VALUE_999"},
            correlation_id="corr-stage2",
        )
        assert stage_2_result.valid is False

        assert len(recorded_events) == 2
        for event, expected_code, secret_value in (
            (
                recorded_events[0],
                ErrorCode.VARIABLES_INVALID_STRUCTURE,
                "SECRET_STAGE1_VALUE_789",
            ),
            (
                recorded_events[1],
                ErrorCode.QUERY_SYNTAX_ERROR,
                "SECRET_STAGE2_VALUE_999",
            ),
        ):
            assert event.event_type == "validation_denied"
            assert expected_code in event.error_codes
            assert event.query_fingerprint is None
            assert event.operation_name is None
            assert event.operation_type is None
            assert secret_value not in event.model_dump_json()


class TestAuditHookFailureContainment:
    """Verify fail-open default vs fail_closed_audit=True behavior (G-6)."""

    def test_fail_open_audit_suppresses_hook_exceptions_during_ingestion_and_validation(
        self,
        rich_sdl: str,
    ) -> None:
        """Verify default fail-open audit suppresses hook failures without breaking outcomes."""

        def failing_hook(event: AuditEvent) -> None:
            """Raise an error with a secret sentinel to verify suppression."""
            raise RuntimeError("secret_audit_sink_password_open")

        catalog = SchemaCatalog.from_sdl(
            rich_sdl,
            audit_hook=failing_hook,
        )
        validator = QueryValidator(
            catalog,
            audit_hook=failing_hook,
        )
        pass_result = validator.validate("query { viewer { id } }")
        assert pass_result.valid is True
        assert pass_result.document is not None

        deny_result = validator.validate("query { __schema { queryType { name } } }")
        assert deny_result.valid is False
        assert [error.code for error in deny_result.errors] == [
            ErrorCode.INTROSPECTION_FORBIDDEN
        ]

    def test_raising_audit_hook_on_failed_ingestion_respects_fail_open_and_fail_closed(
        self,
    ) -> None:
        """Verify hook crashes during failed ingestion follow default fail-open vs fail-closed."""

        def failing_hook(event: AuditEvent) -> None:
            """Raise an exception containing a secret string."""
            raise RuntimeError("secret_audit_sink_password_failed_ingest")

        with pytest.raises(SchemaEngineError) as fail_open_error:
            SchemaCatalog.from_sdl("type Query { broken(", audit_hook=failing_hook)
        open_canonical = fail_open_error.value.error
        assert open_canonical.code == ErrorCode.SCHEMA_INGESTION_ERROR
        assert open_canonical.category == ErrorCategory.TERMINAL
        assert (
            "secret_audit_sink_password_failed_ingest"
            not in f"{open_canonical.message} {open_canonical.details}"
        )

        with pytest.raises(SchemaEngineError) as fail_closed_error:
            SchemaCatalog.from_sdl(
                "type Query { broken(",
                audit_hook=failing_hook,
                fail_closed_audit=True,
            )
        closed_canonical = fail_closed_error.value.error
        assert closed_canonical.code == ErrorCode.AUDIT_HOOK_FAILURE
        assert closed_canonical.category == ErrorCategory.TERMINAL
        assert (
            "secret_audit_sink_password_failed_ingest"
            not in f"{closed_canonical.message} {closed_canonical.details}"
        )

    def test_fail_closed_audit_raises_on_ingestion_and_redacts_hook_exception(
        self,
        tmp_path: Path,
        rich_sdl: str,
    ) -> None:
        """Verify fail_closed_audit=True turns ingestion hook crashes into AUDIT_HOOK_FAILURE."""

        def failing_hook(event: AuditEvent) -> None:
            """Raise an exception containing a secret string."""
            raise RuntimeError("secret_audit_sink_password_ingest")

        schema_file = tmp_path / "valid.graphql"
        schema_file.write_text(rich_sdl, encoding="utf-8")
        introspection_payload = build_introspection_payload(rich_sdl)

        for invocation in (
            lambda: SchemaCatalog.from_sdl(
                rich_sdl,
                audit_hook=failing_hook,
                fail_closed_audit=True,
            ),
            lambda: SchemaCatalog.from_sdl_file(
                schema_file,
                audit_hook=failing_hook,
                fail_closed_audit=True,
            ),
            lambda: SchemaCatalog.from_introspection(
                introspection_payload,
                audit_hook=failing_hook,
                fail_closed_audit=True,
            ),
        ):
            with pytest.raises(SchemaEngineError) as error_capture:
                invocation()
            canonical = error_capture.value.error
            assert canonical.code == ErrorCode.AUDIT_HOOK_FAILURE
            assert canonical.category == ErrorCategory.TERMINAL
            assert (
                "secret_audit_sink_password_ingest"
                not in f"{canonical.message} {canonical.details}"
            )

    def test_fail_closed_audit_revokes_passed_document_and_appends_on_denial(
        self,
        default_catalog: SchemaCatalog,
    ) -> None:
        """Verify fail_closed_audit=True revokes ValidatedDocument on pass and appends on denial."""

        def failing_hook(event: AuditEvent) -> None:
            """Raise an exception containing a secret string."""
            raise RuntimeError("secret_audit_sink_password_validate")

        validator = QueryValidator(
            default_catalog,
            audit_hook=failing_hook,
            fail_closed_audit=True,
        )

        revoked_result = validator.validate("query { viewer { id } }")
        assert revoked_result.valid is False
        assert revoked_result.document is None
        assert len(revoked_result.errors) == 1
        revoked_error = revoked_result.errors[0]
        assert revoked_error.code == ErrorCode.AUDIT_HOOK_FAILURE
        assert revoked_error.category == ErrorCategory.TERMINAL
        assert "secret_audit_sink_password_validate" not in (
            f"{revoked_error.message} {revoked_error.details}"
        )

        denied_result = validator.validate("query { __schema { queryType { name } } }")
        assert denied_result.valid is False
        assert denied_result.document is None
        error_codes = [error.code for error in denied_result.errors]
        assert ErrorCode.INTROSPECTION_FORBIDDEN in error_codes
        assert error_codes[-1] == ErrorCode.AUDIT_HOOK_FAILURE
        for error in denied_result.errors:
            assert (
                "secret_audit_sink_password_validate"
                not in f"{error.message} {error.details}"
            )


class TestOfflineDeterminismAndImportIsolation:
    """Verify zero network I/O, forbidden-import exclusion, and hash-seed determinism (INV-10)."""

    def test_schema_engine_executes_without_network_io(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rich_sdl: str,
    ) -> None:
        """Verify full ingestion, navigation, and validation flows never open sockets."""

        def forbid_network(*arguments: Any, **keyword_arguments: Any) -> Any:
            """Fail immediately if any code attempts network socket access."""
            raise AssertionError("schema_engine must perform zero network I/O.")

        monkeypatch.setattr(socket, "socket", forbid_network)
        monkeypatch.setattr(socket, "create_connection", forbid_network)

        introspection_payload = build_introspection_payload(rich_sdl)
        catalog = SchemaCatalog.from_introspection(introspection_payload)
        summary = catalog.reduced_operation_summary()
        page = catalog.list_operations()
        inspection = catalog.inspect_type("User")
        validator = QueryValidator(catalog)
        validation_result = validator.validate("query { viewer { id } }")

        assert summary.total_operations > 0
        assert page.total > 0
        assert inspection.name == "User"
        assert validation_result.valid is True

    def test_schema_engine_never_imports_httpx_langchain_core_or_langgraph(
        self,
    ) -> None:
        """Verify clean-process import and execution loads zero transport or framework modules."""
        probe_script = (
            "import json, sys\n"
            "from langchain_graphql.schema_engine import (\n"
            "    QueryValidator, SchemaCatalog, SchemaPolicy\n"
            ")\n"
            "catalog = SchemaCatalog.from_sdl('type Query { ping: String }', policy=SchemaPolicy())\n"
            "catalog.reduced_operation_summary()\n"
            "catalog.list_operations()\n"
            "catalog.inspect_type('Query')\n"
            "result = QueryValidator(catalog).validate('query { ping }')\n"
            "assert result.valid is True\n"
            "forbidden = [name for name in ('httpx', 'langchain_core', 'langgraph') "
            "if name in sys.modules or any(mod.startswith(name + '.') for mod in sys.modules)]\n"
            "print(json.dumps({'forbidden': forbidden}))\n"
        )
        completed = _run_isolated_python(probe_script)
        assert completed.returncode == 0, completed.stderr
        output = json.loads(completed.stdout)
        assert output["forbidden"] == []

    def test_fingerprints_and_views_are_deterministic_across_python_hash_seeds(
        self,
    ) -> None:
        """Verify identical inputs produce byte-identical fingerprints across PYTHONHASHSEED values."""
        determinism_script = (
            "import json\n"
            "from langchain_graphql.schema_engine import (\n"
            "    QueryValidator, SchemaCatalog, SchemaPolicy\n"
            ")\n"
            "sdl = '''\n"
            "type User { id: ID! name: String }\n"
            "type Query { viewer: User alpha: String zeta: Int }\n"
            "type Mutation { update(id: ID!): Boolean }\n"
            "'''\n"
            "policy = SchemaPolicy(\n"
            "    allow_mutations=False,\n"
            "    query_allowlist=frozenset({'viewer', 'alpha', 'zeta'}),\n"
            "    query_denylist=frozenset({'zeta'}),\n"
            ")\n"
            "catalog = SchemaCatalog.from_sdl(sdl, policy=policy)\n"
            "summary = catalog.reduced_operation_summary()\n"
            "result = QueryValidator(catalog).validate('query { viewer { id } }')\n"
            "assert result.valid is True and result.document is not None\n"
            "print(json.dumps({\n"
            "    'schema_fingerprint': catalog.schema_fingerprint,\n"
            "    'policy_fingerprint': catalog.policy_fingerprint,\n"
            "    'query_fingerprint': result.document.query_fingerprint,\n"
            "    'limits_fingerprint': result.document.limits_fingerprint,\n"
            "    'summary_json': summary.model_dump_json(),\n"
            "}, sort_keys=True))\n"
        )
        run_one = _run_isolated_python(determinism_script, hash_seed="1")
        run_two = _run_isolated_python(determinism_script, hash_seed="987654")
        assert run_one.returncode == 0, run_one.stderr
        assert run_two.returncode == 0, run_two.stderr
        assert run_one.stdout == run_two.stdout
