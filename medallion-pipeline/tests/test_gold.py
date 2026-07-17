"""Tests for the Gold agent.

_apply_gold_rules is pure Python, so it is tested directly.
execute_gold is the AI entry point, so the agent is mocked.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv

import pandas as pd
import pytest
from unittest.mock import patch

from agents.gold_agent import _apply_gold_rules, execute_gold


def _make_gold_sttm(tmp_path, rows):
    sttm_path = tmp_path / "gold_sttm.csv"
    fieldnames = [
        "source_table",
        "source_schema",
        "source_column",
        "target_column",
        "target_table",
        "transformation_type",
        "transformation_logic",
    ]
    with sttm_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return sttm_path


def _passthrough_sttm(tmp_path, source_table, columns, target_table=None):
    if target_table is None:
        target_table = source_table
    rows = [
        {
            "source_table": source_table,
            "source_schema": "gold",
            "source_column": col,
            "target_column": col,
            "target_table": target_table,
            "transformation_type": "",
            "transformation_logic": "",
        }
        for col in columns
    ]
    return _make_gold_sttm(tmp_path, rows)


def _mock_agent_that_calls_tool(tool):
    class MockAgent:
        def run(self, task_description):
            return tool()

    return MockAgent()


class TestApplyGoldRules:
    def test_output_written_for_each_target_table(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.gold_agent.GOLD_DIR", tmp_path)

        input_1 = tmp_path / "sales.parquet"
        input_2 = tmp_path / "customers.parquet"
        pd.DataFrame({"pk_sales_silver_id": [1], "amount": [100]}).to_parquet(input_1, index=False, engine="pyarrow")
        pd.DataFrame({"pk_customers_silver_id": [1], "name": ["Alice"]}).to_parquet(input_2, index=False, engine="pyarrow")

        sttm_path = _make_gold_sttm(tmp_path, [
            {
                "source_table": "sales",
                "source_schema": "gold",
                "source_column": "amount",
                "target_column": "amount",
                "target_table": "sales_summary",
                "transformation_type": "",
                "transformation_logic": "",
            },
            {
                "source_table": "customers",
                "source_schema": "gold",
                "source_column": "name",
                "target_column": "name",
                "target_table": "customer_summary",
                "transformation_type": "",
                "transformation_logic": "",
            },
        ])

        output_paths = _apply_gold_rules([str(input_1), str(input_2)], str(sttm_path), "test-run")

        assert len(output_paths) == 2
        assert all(Path(path).exists() for path in output_paths)

    def test_output_is_valid_parquet(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.gold_agent.GOLD_DIR", tmp_path)

        input_file = tmp_path / "sales.parquet"
        pd.DataFrame({"pk_sales_silver_id": [1], "amount": [100]}).to_parquet(input_file, index=False, engine="pyarrow")
        sttm_path = _passthrough_sttm(tmp_path, "sales", ["pk_sales_silver_id", "amount"], target_table="sales_summary")

        output_paths = _apply_gold_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert list(output_df.columns) == ["pk_gold_id", "pk_sales_silver_id", "amount"]
        assert output_df.iloc[0]["pk_gold_id"] == 1

    def test_multiple_target_tables(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.gold_agent.GOLD_DIR", tmp_path)

        input_sales = tmp_path / "sales.parquet"
        input_customers = tmp_path / "customers.parquet"
        pd.DataFrame({"pk_sales_silver_id": [1], "amount": [100]}).to_parquet(input_sales, index=False, engine="pyarrow")
        pd.DataFrame({"pk_customers_silver_id": [1], "name": ["Alice"]}).to_parquet(input_customers, index=False, engine="pyarrow")

        sttm_path = _make_gold_sttm(tmp_path, [
            {
                "source_table": "sales",
                "source_schema": "gold",
                "source_column": "amount",
                "target_column": "amount",
                "target_table": "sales_summary",
                "transformation_type": "",
                "transformation_logic": "",
            },
            {
                "source_table": "customers",
                "source_schema": "gold",
                "source_column": "name",
                "target_column": "name",
                "target_table": "customer_summary",
                "transformation_type": "",
                "transformation_logic": "",
            },
        ])

        output_paths = _apply_gold_rules([str(input_sales), str(input_customers)], str(sttm_path), "test-run")

        assert len(output_paths) == 2
        assert output_paths[0].endswith("sales_summary.parquet")
        assert output_paths[1].endswith("customer_summary.parquet")

    def test_column_subset_applied(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.gold_agent.GOLD_DIR", tmp_path)

        input_file = tmp_path / "sales.parquet"
        pd.DataFrame({"pk_sales_silver_id": [1], "keep": [100], "drop": [200]}).to_parquet(input_file, index=False, engine="pyarrow")
        sttm_path = _make_gold_sttm(tmp_path, [
            {
                "source_table": "sales",
                "source_schema": "gold",
                "source_column": "keep",
                "target_column": "keep",
                "target_table": "sales_summary",
                "transformation_type": "",
                "transformation_logic": "",
            },
        ])

        output_paths = _apply_gold_rules([str(input_file)], str(sttm_path), "test-run")
        output_df = pd.read_parquet(output_paths[0], engine="pyarrow")

        assert "keep" in output_df.columns
        assert "drop" not in output_df.columns


class TestExecuteGold:
    def test_execute_gold_returns_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.gold_agent.GOLD_DIR", tmp_path)

        input_file = tmp_path / "sales.parquet"
        pd.DataFrame({"pk_sales_silver_id": [1], "amount": [100]}).to_parquet(input_file, index=False, engine="pyarrow")
        sttm_path = _passthrough_sttm(tmp_path, "sales", ["pk_sales_silver_id", "amount"], target_table="sales_summary")

        monkeypatch.setattr(
            "agents.gold_agent._create_gold_agent",
            lambda input_files, sttm_path_arg, run_id: _mock_agent_that_calls_tool(lambda: "[]"),
        )

        with patch("agents.gold_agent.AuditLogger") as mock_audit:
            mock_audit.return_value.log = lambda *args, **kwargs: None
            output_paths = execute_gold([str(input_file)], str(sttm_path), "test-run", "run gold")

        assert isinstance(output_paths, list)
        assert len(output_paths) == 1
        assert Path(output_paths[0]).exists()
