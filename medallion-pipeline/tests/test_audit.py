import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile

import pandas as pd  # noqa: F401
import pytest

from core.audit import AuditLogger


class TestAuditLogger:
    def test_log_creates_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr("core.audit.AUDIT_DIR", tmp_path)
        logger = AuditLogger("test-run-123")

        logger.log(agent="tester", action="test_action", detail="ok")

        assert logger.log_file_path.exists()

        logs = logger.get_logs()
        assert len(logs) == 1
        assert logs[0]["run_id"] == "test-run-123"
        assert logs[0]["agent"] == "tester"
        assert logs[0]["action"] == "test_action"
        assert logs[0]["detail"] == "ok"

    def test_multiple_logs_appended(self, tmp_path, monkeypatch):
        monkeypatch.setattr("core.audit.AUDIT_DIR", tmp_path)
        logger = AuditLogger("test-run-234")

        logger.log(agent="tester", action="first_action")
        logger.log(agent="tester", action="second_action")

        logs = logger.get_logs()
        assert len(logs) == 2
        assert logs[0]["action"] == "first_action"
        assert logs[1]["action"] == "second_action"

    def test_get_logs_empty_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr("core.audit.AUDIT_DIR", tmp_path)
        logger = AuditLogger("test-run-empty")
        logger.log_file_path.unlink(missing_ok=True)

        logs = logger.get_logs()
        assert logs == []
