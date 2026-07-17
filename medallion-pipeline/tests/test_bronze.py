"""Tests for the Bronze agent.

_apply_bronze_rules is pure Python, so it is tested directly.
execute_bronze is the AI entry point, so the agent is mocked.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile

import pandas as pd
import pytest
from unittest.mock import patch

from agents.bronze_agent import _apply_bronze_rules, execute_bronze


def _make_sttm_csv(tmp_path, extra_rows=None):
    sttm_path = tmp_path / "bronze_sttm.csv"
    rows = [
        {
            "source_table": "data",
            "source_schema": "landing",
            "source_column": "value",
            "target_column": "value",
            "transformation_type": "numeric",
            "transformation_logic": "numeric",
        },
        {
            "source_table": "data",
            "source_schema": "landing",
            "source_column": "old_name",
            "target_column": "new_name",
            "transformation_type": "rename",
            "transformation_logic": "",
        },
    ]
    if extra_rows:
        rows.extend(extra_rows)

    with sttm_path.open("w", encoding="utf-8", newline="") as file:
        file.write(
            ",".join(rows[0].keys()) + "\n"
        )
        for row in rows:
            file.write(
                ",".join(str(row[col]) for col in rows[0].keys()) + "\n"
            )
    return sttm_path


def _mock_agent_that_calls_tool(tool):
    class MockAgent:
        def run(self, task_description):
            return tool()

    return MockAgent()


class TestApplyBronzeRules:
    def test_metadata_columns_added(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)
        sample_csv = tmp_path / "data.csv"
        sample_csv.write_text("id,value,old_name\n1,100,foo\n")
        sttm_path = _make_sttm_csv(tmp_path)

        output_paths = _apply_bronze_rules([str(sample_csv)], str(sttm_path), "test-run")

        assert len(output_paths) == 1
        output_df = pd.read_parquet(output_paths[0])
        assert "_load_timestamp" in output_df.columns
        assert "_source_file" in output_df.columns
        assert output_df["_source_file"].iloc[0] == str(sample_csv)

    def test_row_count_preserved(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)
        sample_csv = tmp_path / "data.csv"
        sample_csv.write_text("id,value,old_name\n1,100,foo\n2,200,bar\n3,300,baz\n")
        sttm_path = _make_sttm_csv(tmp_path)

        output_paths = _apply_bronze_rules([str(sample_csv)], str(sttm_path), "test-run")

        output_df = pd.read_parquet(output_paths[0])
        assert len(output_df) == 3

    def test_column_rename_applied(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)
        sample_csv = tmp_path / "data.csv"
        sample_csv.write_text("id,value,old_name\n1,100,foo\n")
        sttm_path = _make_sttm_csv(tmp_path)

        output_paths = _apply_bronze_rules([str(sample_csv)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0])

        assert "new_name" in output_df.columns
        assert "old_name" not in output_df.columns

    def test_multiple_files_produce_multiple_outputs(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)
        sample_csv_1 = tmp_path / "data.csv"
        sample_csv_1.write_text("id,value,old_name\n1,100,foo\n")
        sample_csv_2 = tmp_path / "other.csv"
        sample_csv_2.write_text("id,value,old_name\n2,200,bar\n")

        sttm_path = _make_sttm_csv(tmp_path, extra_rows=[
            {
                "source_table": "other",
                "source_schema": "landing",
                "source_column": "value",
                "target_column": "value",
                "transformation_type": "numeric",
                "transformation_logic": "numeric",
            }
        ])

        output_paths = _apply_bronze_rules([str(sample_csv_1), str(sample_csv_2)], str(sttm_path), "test-run")

        assert len(output_paths) == 2
        assert all(Path(path).exists() for path in output_paths)

    def test_output_file_is_valid_parquet(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)
        sample_csv = tmp_path / "data.csv"
        sample_csv.write_text("id,value,old_name\n1,100,foo\n")
        sttm_path = _make_sttm_csv(tmp_path)

        output_paths = _apply_bronze_rules([str(sample_csv)], str(sttm_path), "test-run")

        output_df = pd.read_parquet(output_paths[0])
        assert list(output_df.columns) == ["id", "value", "new_name", "_load_timestamp", "_source_file"]


class TestExecuteBronze:
    def test_execute_bronze_returns_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.bronze_agent.BRONZE_DIR", tmp_path)

        sample_csv = tmp_path / "data.csv"
        sample_csv.write_text("id,value,old_name\n1,100,foo\n")
        sttm_path = _make_sttm_csv(tmp_path)

        monkeypatch.setattr(
            "agents.bronze_agent._create_bronze_agent",
            lambda input_files, sttm_path_arg, run_id: _mock_agent_that_calls_tool(lambda: "[]"),
        )

        with patch("agents.bronze_agent.AuditLogger") as mock_audit:
            mock_audit.return_value.log = lambda *args, **kwargs: None
            output_paths = execute_bronze([str(sample_csv)], str(sttm_path), "test-run", "run bronze")

        assert isinstance(output_paths, list)
        assert len(output_paths) == 1
        assert Path(output_paths[0]).exists()
