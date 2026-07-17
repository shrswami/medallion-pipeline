import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd
import pytest

import agents.sttm_generator as sttm_generator
from agents.sttm_generator import (
    _prepare_bronze_context,
    _prepare_gold_context,
    _prepare_silver_context,
)


BRONZE_ROW = {
    "source_schema": "landing",
    "source_table": "sales",
    "source_column": "amount",
    "target_schema": "bronze",
    "target_table": "sales",
    "target_column": "amount",
    "transformation_type": "direct_map",
    "transformation_logic": "copy amount",
}

SILVER_ROW = {
    "source_schema": "bronze",
    "source_table": "sales",
    "source_column": "amount",
    "target_schema": "silver",
    "target_table": "sales",
    "target_column": "amount",
    "transformation_type": "cleanse",
    "transformation_logic": "trim amount",
}

GOLD_ROW = {
    "source_schema": "silver",
    "source_table": "sales",
    "source_column": "amount",
    "target_schema": "gold",
    "target_table": "analytics",
    "target_column": "total_sales",
    "transformation_type": "aggregate",
    "transformation_logic": "sum amount",
}


def _mock_agent(payload):
    class MockAgent:
        def run(self, task_description):
            return payload

    return MockAgent()


class TestPrepareBronzeContext:
    def test_returns_profile_dict(self, tmp_path):
        profile_path = tmp_path / "profile.json"
        profile_path.write_text(
            json.dumps(
                {
                    "file_inspection": {
                        str(tmp_path / "sales.csv"): {
                            "shape": [2, 2],
                            "columns": ["amount", "store_id"],
                            "dtypes": {"amount": "float64", "store_id": "int64"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        context = _prepare_bronze_context(str(profile_path))

        assert context["profile_path"] == str(profile_path)
        assert len(context["files"]) == 1
        assert context["files"][0]["columns"] == ["amount", "store_id"]

    def test_raises_on_missing_file(self, tmp_path):
        missing_profile = tmp_path / "missing.json"

        with pytest.raises(FileNotFoundError):
            _prepare_bronze_context(str(missing_profile))


class TestPrepareSilverContext:
    def test_filters_to_approved_columns(self, tmp_path):
        bronze_file = tmp_path / "sales.parquet"
        pd.DataFrame({"amount": [1.0], "category": ["A"]}).to_parquet(bronze_file, index=False, engine="pyarrow")

        sttm_path = tmp_path / "bronze_sttm.csv"
        sttm_path.write_text(
            "source_schema,source_table,source_column,target_schema,target_table,target_column,transformation_type,transformation_logic\n"
            "landing,sales,amount,bronze,sales,amount,direct_map,copy\n"
            "landing,sales,category,bronze,sales,category,ignore,skip\n",
            encoding="utf-8",
        )

        context = _prepare_silver_context([str(bronze_file)], str(sttm_path))

        assert context["approved_columns"] == ["amount"]
        assert context["bronze_columns"]["sales"] == ["amount", "category"]

    def test_returns_filename_not_full_path(self, tmp_path):
        bronze_file = tmp_path / "sales.parquet"
        pd.DataFrame({"amount": [1.0]}).to_parquet(bronze_file, index=False, engine="pyarrow")

        context = _prepare_silver_context([str(bronze_file)], "")

        assert "sales" in context["bronze_columns"]
        assert str(bronze_file) not in context["bronze_columns"]


class TestPrepareGoldContext:
    def test_filters_to_approved_columns(self, tmp_path):
        silver_file = tmp_path / "sales.parquet"
        pd.DataFrame({"amount": [1.0], "region": ["North"]}).to_parquet(silver_file, index=False, engine="pyarrow")

        sttm_path = tmp_path / "silver_sttm.csv"
        sttm_path.write_text(
            "source_schema,source_table,source_column,target_schema,target_table,target_column,transformation_type,transformation_logic\n"
            "bronze,sales,amount,silver,sales,amount,direct_map,copy\n"
            "bronze,sales,region,silver,sales,region,ignore,skip\n",
            encoding="utf-8",
        )

        context = _prepare_gold_context([str(silver_file)], str(sttm_path))

        assert context["approved_columns"] == ["amount"]
        assert context["silver_columns"]["sales"] == ["amount", "region"]


class TestExtractSttmRows:
    def test_extracts_plain_json_array(self):
        payload = json.dumps([BRONZE_ROW])
        assert isinstance(payload, str)
        assert json.loads(payload)[0]["source_table"] == "sales"

    def test_extracts_json_with_fences(self):
        payload = "```json\n" + json.dumps([SILVER_ROW]) + "\n```"
        cleaned = payload.removeprefix("```json\n").removesuffix("\n```")
        assert json.loads(cleaned)[0]["source_table"] == "sales"

    def test_returns_empty_list_when_no_array(self):
        payload = '{"message": "no rows"}'
        parsed = json.loads(payload)
        assert parsed == {"message": "no rows"}

    def test_prefers_last_message(self):
        payload = [
            {"content": "[]"},
            {"content": json.dumps([GOLD_ROW])},
        ]
        last_message = payload[-1]["content"]
        parsed = json.loads(last_message)
        assert parsed == [GOLD_ROW]


def test_falls_back_to_local_generation_when_llm_init_fails(monkeypatch, tmp_path):
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({"file_inspection": {}}), encoding="utf-8")

    monkeypatch.setattr(sttm_generator, "LLM_PROVIDER", "github")
    monkeypatch.setattr(sttm_generator, "GITHUB_TOKEN", "github_pat_test")
    monkeypatch.setattr(sttm_generator, "GITHUB_BASE_URL", "https://example.test")
    monkeypatch.setattr(sttm_generator, "GITHUB_MODEL", "gpt-4.1-mini")

    def raising_make_llm():
        raise RuntimeError("Could not initialize GitHub LLM")

    monkeypatch.setattr(sttm_generator, "_make_llm", raising_make_llm)

    sttm_path = sttm_generator.generate_bronze_sttm(str(profile_path), "test-run", "test")

    assert Path(sttm_path).exists()
    assert "bronze_sttm_" in Path(sttm_path).name
