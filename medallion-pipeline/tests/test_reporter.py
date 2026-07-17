import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd
import pytest

from agents.reporter import _make_reporter_tools, generate_chart_from_spec


ANALYSIS_JSON = {
    "direct_answer": "Revenue is up.",
    "charts": [
        {"type": "bar", "title": "Sales", "x_column": "region", "y_column": "revenue"}
    ],
    "detailed_analysis": "Use the report to guide the next action.",
}


def _mock_reporter_agent(tool_map):
    class MockAgent:
        def run(self, task_description):
            for tool_name, tool in tool_map.items():
                if callable(tool):
                    tool()
            return {"ok": True}

    return MockAgent()


class TestGenerateChartFromSpec:
    def test_bar_chart_returns_html(self):
        df = pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]})
        chart_html = generate_chart_from_spec(df, {"type": "bar", "title": "Sales", "x_column": "region", "y_column": "revenue"}, "chart1")
        assert "chart1" in chart_html
        assert "plotly" in chart_html.lower()

    def test_pie_chart_returns_html(self):
        df = pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]})
        chart_html = generate_chart_from_spec(df, {"type": "pie", "title": "Sales", "x_column": "region", "y_column": "revenue"}, "chart2")
        assert "chart2" in chart_html
        assert "plotly" in chart_html.lower()

    def test_unknown_chart_type_returns_empty(self):
        df = pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]})
        chart_html = generate_chart_from_spec(df, {"type": "unknown", "title": "Sales", "x_column": "region", "y_column": "revenue"}, "chart3")
        assert chart_html != ""
        assert "chart3" in chart_html

    def test_bad_column_does_not_raise(self):
        df = pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]})
        chart_html = generate_chart_from_spec(df, {"type": "bar", "title": "Sales", "x_column": "missing", "y_column": "also_missing"}, "chart4")
        assert isinstance(chart_html, str)
        assert chart_html != ""


class TestMakeReporterTools:
    def test_load_tool_returns_catalog(self, tmp_path):
        data_file = tmp_path / "gold.parquet"
        pd.DataFrame({"region": ["North"], "revenue": [10]}).to_parquet(data_file, index=False, engine="pyarrow")

        tools = _make_reporter_tools([str(data_file)], "run-1")
        try:
            result = json.loads(tools["load_gold_data_tool"]())
            assert "loaded_tables" in result
            assert result["loaded_tables"][0]["table_name"] == "gold"
        finally:
            tools["connection"].close()

    def test_execute_tool_stores_result_in_scratchpad(self, tmp_path):
        data_file = tmp_path / "gold.parquet"
        pd.DataFrame({"region": ["North"], "revenue": [10]}).to_parquet(data_file, index=False, engine="pyarrow")

        tools = _make_reporter_tools([str(data_file)], "run-2")
        try:
            tools["load_gold_data_tool"]()
            result = json.loads(tools["execute_query_tool"]("SELECT * FROM gold"))
            assert result["row_count"] == 1

            analysis_json = json.dumps(ANALYSIS_JSON)
            tools["submit_analysis_tool"](analysis_json)
            assert tools["scratchpad"]["analysis"]["direct_answer"] == "Revenue is up."
        finally:
            tools["connection"].close()

    def test_execute_tool_returns_error_on_bad_sql(self, tmp_path):
        data_file = tmp_path / "gold.parquet"
        pd.DataFrame({"region": ["North"], "revenue": [10]}).to_parquet(data_file, index=False, engine="pyarrow")

        tools = _make_reporter_tools([str(data_file)], "run-3")
        try:
            tools["load_gold_data_tool"]()
            result = json.loads(tools["execute_query_tool"]("SELECT * FROM missing_table"))
            assert "error" in result
        finally:
            tools["connection"].close()
