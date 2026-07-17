import tempfile
from pathlib import Path

from agents.orchestrator import (
    run_bronze_to_silver_sttm,
    run_gold_and_report,
    run_silver_to_gold_sttm,
    run_until_bronze_sttm,
)


def _fake_run_supervisor(tools, phase_goal, phase_name, run_id):
    for tool in tools:
        tool_obj = tool["func"]
        if hasattr(tool_obj, "invoke"):
            tool_obj.invoke({"goal": phase_goal})
        elif callable(tool_obj):
            tool_obj(phase_goal)
        elif hasattr(tool_obj, "func"):
            tool_obj.func(phase_goal)
    return {}


def test_run_until_bronze_sttm_sets_bronze_paths(monkeypatch, tmp_path):
    sample_csv = tmp_path / "data.csv"
    sample_csv.write_text("id,value\n1,100\n")
    profile_path = tmp_path / "profile.json"
    bronze_path = tmp_path / "bronze_sttm.csv"

    monkeypatch.setattr("agents.orchestrator._run_supervisor", _fake_run_supervisor)
    monkeypatch.setattr("agents.orchestrator.profile_multiple_datasets", lambda uploaded_files, run_id, description: str(profile_path))
    monkeypatch.setattr("agents.orchestrator.generate_bronze_sttm", lambda profile_path_arg, run_id, description: str(bronze_path))

    state = run_until_bronze_sttm([str(sample_csv)], "Estimate campaign uplift")

    assert state["status"] == "awaiting_bronze_sttm_approval"
    assert state["profile_path"] == str(profile_path)
    assert state["sttm_bronze_path"] == str(bronze_path)
    assert state["uploaded_files"] == [str(sample_csv)]
    assert state["business_intent"] == "Estimate campaign uplift"


def test_run_bronze_to_silver_sttm_advances_state(monkeypatch):
    state = {
        "run_id": "test-run",
        "uploaded_files": ["/tmp/data.csv"],
        "sttm_bronze_path": "/tmp/bronze_sttm.csv",
        "bronze_output_paths": [],
        "silver_output_paths": [],
        "sttm_silver_path": "",
        "status": "awaiting_bronze_sttm_approval",
        "silver_sttm_approved": False,
        "bronze_sttm_approved": False,
        "gold_sttm_approved": False,
        "gold_output_paths": [],
        "business_intent": "",
        "report_path": "",
        "error": "",
    }

    monkeypatch.setattr("agents.orchestrator._run_supervisor", _fake_run_supervisor)
    monkeypatch.setattr("agents.orchestrator.execute_bronze", lambda uploaded_files, sttm_bronze_path, run_id, description: ["/tmp/bronze_output.parquet"])
    monkeypatch.setattr("agents.orchestrator.generate_silver_sttm", lambda bronze_output_paths, sttm_bronze_path, run_id, description: "/tmp/silver_sttm.csv")

    updated_state = run_bronze_to_silver_sttm(state)

    assert updated_state["bronze_sttm_approved"] is True
    assert updated_state["status"] == "awaiting_silver_sttm_approval"
    assert updated_state["bronze_output_paths"] == ["/tmp/bronze_output.parquet"]
    assert updated_state["sttm_silver_path"] == "/tmp/silver_sttm.csv"


def test_run_silver_to_gold_sttm_advances_state(monkeypatch):
    state = {
        "run_id": "test-run",
        "bronze_output_paths": ["/tmp/bronze_output.parquet"],
        "sttm_silver_path": "/tmp/silver_sttm.csv",
        "silver_output_paths": [],
        "sttm_gold_path": "",
        "status": "awaiting_silver_sttm_approval",
        "silver_sttm_approved": False,
        "gold_sttm_approved": False,
        "business_intent": "Deliver weekly sales trends",
        "report_path": "",
        "error": "",
    }

    monkeypatch.setattr("agents.orchestrator._run_supervisor", _fake_run_supervisor)
    monkeypatch.setattr("agents.orchestrator.execute_silver", lambda bronze_output_paths, sttm_silver_path, run_id, description: ["/tmp/silver_output.parquet"])
    monkeypatch.setattr("agents.orchestrator.generate_gold_sttm", lambda silver_output_paths, sttm_silver_path, business_intent, run_id, description: "/tmp/gold_sttm.csv")

    updated_state = run_silver_to_gold_sttm(state)

    assert updated_state["silver_sttm_approved"] is True
    assert updated_state["status"] == "awaiting_gold_sttm_approval"
    assert updated_state["silver_output_paths"] == ["/tmp/silver_output.parquet"]
    assert updated_state["sttm_gold_path"] == "/tmp/gold_sttm.csv"


def test_run_gold_and_report_completes_pipeline(monkeypatch):
    state = {
        "run_id": "test-run",
        "silver_output_paths": ["/tmp/silver_output.parquet"],
        "sttm_gold_path": "/tmp/gold_sttm.csv",
        "gold_output_paths": [],
        "report_path": "",
        "status": "awaiting_gold_sttm_approval",
        "gold_sttm_approved": False,
        "business_intent": "Measure conversion performance",
        "error": "",
    }

    monkeypatch.setattr("agents.orchestrator._run_supervisor", _fake_run_supervisor)
    monkeypatch.setattr("agents.orchestrator.execute_gold", lambda silver_output_paths, sttm_gold_path, run_id, description: ["/tmp/gold_output.parquet"])
    monkeypatch.setattr("agents.orchestrator.generate_report", lambda gold_output_paths, business_intent, run_id, description: "/tmp/executive_report.html")

    updated_state = run_gold_and_report(state)

    assert updated_state["gold_sttm_approved"] is True
    assert updated_state["status"] == "completed"
    assert updated_state["gold_output_paths"] == ["/tmp/gold_output.parquet"]
    assert updated_state["report_path"] == "/tmp/executive_report.html"
