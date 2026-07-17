from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from core.audit import AuditLogger
from core.config import (
    BRONZE_DIR,
    GITHUB_BASE_URL,
    GITHUB_MODEL,
    GITHUB_TOKEN,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from core.observability import AgentTrace


BRONZE_AGENT_PROMPT = (
    "You MUST call both tools: inspect_task_tool then bronze_ingestion_tool. "
    "Don't just plan - actually execute by calling the tool. "
    "Planning without executing is FAILURE."
)


def _inspect_task(input_files: Sequence[str], sttm_path: str) -> Dict[str, Any]:
    inspection: Dict[str, Any] = {"files": [], "sttm_rules": []}

    for file_path in input_files:
        path_obj = Path(file_path)
        if not path_obj.exists():
            inspection["files"].append({"file": str(path_obj), "error": "not_found"})
            continue

        try:
            df = pd.read_csv(path_obj)
            inspection["files"].append(
                {
                    "file": str(path_obj),
                    "shape": df.shape,
                    "columns": list(df.columns),
                }
            )
        except Exception as exc:
            inspection["files"].append(
                {"file": str(path_obj), "error": str(exc)}
            )

    sttm_file = Path(sttm_path)
    if sttm_file.exists():
        try:
            with sttm_file.open("r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                inspection["sttm_rules"] = [row for row in reader]
        except Exception as exc:
            inspection["sttm_rules"] = [{"error": str(exc)}]
    else:
        inspection["sttm_rules"] = [{"error": "sttm_not_found"}]

    return inspection


def _load_sttm_rules(sttm_path: str) -> List[Dict[str, Any]]:
    sttm_file = Path(sttm_path)
    if not sttm_file.exists():
        return []

    with sttm_file.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return [row for row in reader]


def _apply_bronze_rules(input_files: Sequence[str], sttm_path: str, run_id: str) -> List[str]:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    rules = _load_sttm_rules(sttm_path)
    output_paths: List[str] = []
    load_timestamp = datetime.now(timezone.utc).isoformat()

    for file_path in input_files:
        path_obj = Path(file_path)
        if not path_obj.exists():
            continue

        df = pd.read_csv(path_obj)
        file_stem = path_obj.stem
        relevant_rules = [
            rule for rule in rules
            if rule.get("source_table") == file_stem or rule.get("source_schema") == "landing"
        ]

        rename_map: Dict[str, str] = {}
        casts: Dict[str, str] = {}
        metadata_columns: List[Dict[str, str]] = []

        for rule in relevant_rules:
            source_col = rule.get("source_column")
            target_col = rule.get("target_column")
            transformation_type = rule.get("transformation_type", "").lower()
            transformation_logic = rule.get("transformation_logic", "").lower()

            if source_col and target_col and source_col in df.columns:
                if source_col != target_col:
                    rename_map[source_col] = target_col

                if "datetime" in transformation_type or "datetime" in transformation_logic:
                    casts[target_col] = "datetime"
                elif "numeric" in transformation_type or "numeric" in transformation_logic:
                    casts[target_col] = "numeric"
                elif "int" in transformation_type or "float" in transformation_type:
                    casts[target_col] = "numeric"

            if transformation_type == "metadata" or target_col in ["_load_timestamp", "_source_file"]:
                metadata_columns.append({"target_column": target_col})

        if rename_map:
            df = df.rename(columns=rename_map)

        for col_name, cast_type in casts.items():
            if cast_type == "datetime" and col_name in df.columns:
                df[col_name] = pd.to_datetime(df[col_name], errors="coerce")
            elif cast_type == "numeric" and col_name in df.columns:
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

        df["_load_timestamp"] = load_timestamp
        df["_source_file"] = str(path_obj)

        output_path = BRONZE_DIR / f"{file_stem}_bronze.parquet"
        df.to_parquet(output_path, index=False, engine="pyarrow")
        output_paths.append(str(output_path))

    return output_paths


def _make_bronze_tools(input_files: Sequence[str], sttm_path: str, run_id: str):
    def inspect_task_tool() -> str:
        return json.dumps(_inspect_task(input_files, sttm_path), indent=2)

    def bronze_ingestion_tool() -> str:
        return json.dumps(_apply_bronze_rules(input_files, sttm_path, run_id), indent=2)

    return inspect_task_tool, bronze_ingestion_tool


def _make_llm():
    provider = (LLM_PROVIDER or "").lower()

    if provider == "github":
        try:
            # from langchain.chat_models import ChatOpenAI
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=GITHUB_MODEL,
                api_key=GITHUB_TOKEN,
                base_url=GITHUB_BASE_URL,
            )
            # return ChatOpenAI(
            #     model_name=GITHUB_MODEL,
            #     openai_api_key=GITHUB_TOKEN,
            #     base_url=GITHUB_BASE_URL,
            # )
        except Exception as exc:
            print("Could not initialize GitHub LLM bronze agent:", exc)
            raise RuntimeError(f"Could not initialize GitHub LLM") from exc

    if provider == "openai":
        try:
            from langchain.chat_models import ChatOpenAI

            return ChatOpenAI(model_name=OPENAI_MODEL, openai_api_key=OPENAI_API_KEY)
        except Exception as exc:
            raise RuntimeError("Could not initialize OpenAI LLM") from exc

    if provider == "groq":
        try:
            from langchain_groq.chat_models import ChatGroq

            return ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY)
        except Exception as exc:
            raise RuntimeError("Could not initialize Groq LLM") from exc

    if provider == "gemini":
        try:
            from langchain.chat_models import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model_name=GEMINI_MODEL, api_key=GOOGLE_API_KEY)
        except Exception as exc:
            raise RuntimeError("Could not initialize Google Gemini LLM") from exc

    raise RuntimeError("No valid LLM provider configured")


def _create_bronze_agent(input_files: Sequence[str], sttm_path: str, run_id: str):
    inspect_task_tool, bronze_ingestion_tool = _make_bronze_tools(input_files, sttm_path, run_id)
    tools = [
        {"name": "inspect_task_tool", "func": inspect_task_tool, "description": "Preview task and STTM rules."},
        {"name": "bronze_ingestion_tool", "func": bronze_ingestion_tool, "description": "Execute Bronze ingestion rules."},
    ]

    @tool
    def inspect_task() -> str:
        """Preview task and STTM rules."""
        return inspect_task_tool()

    @tool
    def bronze_ingestion() -> str:
        """Execute Bronze ingestion rules."""
        return bronze_ingestion_tool()
    
    llm = _make_llm()

    print("initialized llm")
    return create_react_agent(
        model=llm,
        tools=[inspect_task, bronze_ingestion],
        prompt=BRONZE_AGENT_PROMPT,
    )
    # return create_react_agent(
    #     llm=llm,
    #     tools=tools,
    #     system_prompt=BRONZE_AGENT_PROMPT,
    #     verbose=False,
    # )


def execute_bronze(input_files: Sequence[str], sttm_path: str, run_id: str, task_description: str) -> List[str]:
    trace = AgentTrace(agent_name="bronze_agent", run_id=run_id)
    audit = AuditLogger(run_id=run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path, task_description=task_description)
    audit.log(agent="bronze_agent", action="start_bronze_execution", input_files=input_files, sttm_path=sttm_path)

    inspect_task_tool, bronze_ingestion_tool = _make_bronze_tools(input_files, sttm_path, run_id)

    # Try the LLM agent, but never let its failure block the real ingestion.
    try:
        agent = _create_bronze_agent(input_files, sttm_path, run_id)
        agent.invoke({"messages": [{"role": "user", "content": task_description}]})
    except Exception as agent_error:
        audit.log(agent="bronze_agent", action="agent_unavailable", error=str(agent_error))

    output_paths: List[str] = []
    try:
        inspection = json.loads(inspect_task_tool())
        audit.log(agent="bronze_agent", action="inspect_task", inspection=inspection)

        output_paths = json.loads(bronze_ingestion_tool())
        audit.log(agent="bronze_agent", action="bronze_ingestion", output_paths=output_paths)

        trace.set_output(output_paths=output_paths)
        trace.complete(status="success")
        audit.log(agent="bronze_agent", action="complete_bronze_execution", status="success")
    except Exception as error:
        trace.fail(error)
        audit.log(agent="bronze_agent", action="bronze_execution_failed", error=str(error))
        output_paths = []

    return output_paths
