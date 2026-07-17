"""Tests for the Silver agent.

_apply_silver_rules is pure Python, so it is tested directly.
execute_silver is the AI entry point, so the agent is mocked.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import tempfile

import pandas as pd
import pytest
from unittest.mock import patch

from agents.silver_agent import _apply_silver_rules, execute_silver


def _make_silver_sttm(tmp_path, rows):
    sttm_path = tmp_path / "silver_sttm.csv"
    fieldnames = [
        "source_table",
        "source_schema",
        "source_column",
        "target_column",
        "transformation_type",
        "transformation_logic",
    ]
    with sttm_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return sttm_path


def _passthrough_sttm(tmp_path, source_table, columns):
    rows = [
        {
            "source_table": source_table,
            "source_schema": "bronze",
            "source_column": col,
            "target_column": col,
            "transformation_type": "",
            "transformation_logic": "",
        }
        for col in columns
    ]
    return _make_silver_sttm(tmp_path, rows)


def _mock_agent_that_calls_tool(tool):
    class MockAgent:
        def run(self, task_description):
            return tool()

    return MockAgent()


class TestApplySilverRules:
    def test_output_written_for_each_input(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_1 = tmp_path / "data.parquet"
        input_2 = tmp_path / "other.parquet"
        pd.DataFrame({"id": [1], "value": [10]}).to_parquet(input_1, index=False, engine="pyarrow")
        pd.DataFrame({"id": [2], "value": [20]}).to_parquet(input_2, index=False, engine="pyarrow")

        sttm_path = _make_silver_sttm(tmp_path, [
            {
                "source_table": "data",
                "source_schema": "bronze",
                "source_column": "id",
                "target_column": "id",
                "transformation_type": "",
                "transformation_logic": "",
            },
            {
                "source_table": "other",
                "source_schema": "bronze",
                "source_column": "id",
                "target_column": "id",
                "transformation_type": "",
                "transformation_logic": "",
            },
        ])

        output_paths = _apply_silver_rules([str(input_1), str(input_2)], str(sttm_path), "test-run")

        assert len(output_paths) == 2
        assert all(Path(path).exists() for path in output_paths)

    def test_null_handling_fill_mean(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_file = tmp_path / "data.parquet"
        pd.DataFrame({"id": [1, 2, 3], "value": [10.0, None, 30.0]}).to_parquet(input_file, index=False, engine="pyarrow")

        sttm_path = _make_silver_sttm(tmp_path, [
            {
                "source_table": "data",
                "source_schema": "bronze",
                "source_column": "value",
                "target_column": "value",
                "transformation_type": "numeric",
                "transformation_logic": "fill_mean",
            }
        ])

        output_paths = _apply_silver_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert output_df["value"].isna().sum() == 0
        assert output_df.loc[1, "value"] == pytest.approx((10.0 + 30.0) / 2)

    def test_dedup_removes_duplicate_rows(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_file = tmp_path / "data.parquet"
        pd.DataFrame({"id": [1, 1], "value": [10, 10]}).to_parquet(input_file, index=False, engine="pyarrow")

        sttm_path = _passthrough_sttm(tmp_path, "data", ["id", "value"])

        output_paths = _apply_silver_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert len(output_df) == 1

    def test_column_rename_applied(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_file = tmp_path / "data.parquet"
        pd.DataFrame({"id": [1], "old_name": ["foo"]}).to_parquet(input_file, index=False, engine="pyarrow")

        sttm_path = _make_silver_sttm(tmp_path, [
            {
                "source_table": "data",
                "source_schema": "bronze",
                "source_column": "old_name",
                "target_column": "new_name",
                "transformation_type": "rename",
                "transformation_logic": "",
            }
        ])

        output_paths = _apply_silver_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert "new_name" in output_df.columns
        assert "old_name" not in output_df.columns

    def test_output_is_valid_parquet(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_file = tmp_path / "data.parquet"
        pd.DataFrame({"id": [1], "value": [10]}).to_parquet(input_file, index=False, engine="pyarrow")
        sttm_path = _passthrough_sttm(tmp_path, "data", ["id", "value"])

        output_paths = _apply_silver_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert list(output_df.columns) == ["pk_data_silver_id", "id", "value"]
        assert output_df.iloc[0]["pk_data_silver_id"] == 1


class TestExecuteSilver:
    def test_execute_silver_returns_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.silver_agent.SILVER_DIR", tmp_path)

        input_file = tmp_path / "data.parquet"
        pd.DataFrame({"id": [1], "value": [10]}).to_parquet(input_file, index=False, engine="pyarrow")
        sttm_path = _passthrough_sttm(tmp_path, "data", ["id", "value"])

        monkeypatch.setattr(
            "agents.silver_agent._create_silver_agent",
            lambda input_files, sttm_path_arg, run_id: _mock_agent_that_calls_tool(lambda: "[]"),
        )

        with patch("agents.silver_agent.AuditLogger") as mock_audit:
            mock_audit.return_value.log = lambda *args, **kwargs: None
            output_paths = execute_silver([str(input_file)], str(sttm_path), "test-run", "run silver")

        assert isinstance(output_paths, list)
        assert len(output_paths) == 1
        assert Path(output_paths[0]).exists()
