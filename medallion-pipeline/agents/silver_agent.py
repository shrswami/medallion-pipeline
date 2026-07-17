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
    SILVER_DIR,
)
from core.observability import AgentTrace


SILVER_AGENT_PROMPT = (
    "You MUST call both tools: inspect_task_tool then silver_ingestion_tool. "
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
            df = pd.read_parquet(path_obj, engine="pyarrow")
            inspection["files"].append(
                {
                    "file": str(path_obj),
                    "shape": df.shape,
                    "columns": list(df.columns),
                    "dtypes": {col: str(df[col].dtype) for col in df.columns},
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


def _normalize_column_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _load_sttm_rules(sttm_path: str) -> List[Dict[str, Any]]:
    sttm_file = Path(sttm_path)
    if not sttm_file.exists():
        return []

    with sttm_file.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return [row for row in reader]


def _standardize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _standardize_date(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True)
    return parsed.dt.strftime("%Y-%m-%d")


def _apply_silver_rules(input_files: Sequence[str], sttm_path: str, run_id: str) -> List[str]:
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    rules = _load_sttm_rules(sttm_path)
    output_paths: List[str] = []

    for file_path in input_files:
        path_obj = Path(file_path)
        if not path_obj.exists():
            continue

        try:
            df = pd.read_parquet(path_obj, engine="pyarrow")
        except Exception:
            continue

        file_stem = path_obj.stem
        relevant_rules = [
            rule
            for rule in rules
            if str(rule.get("source_table", "")).strip().lower() == file_stem.lower()
            or str(rule.get("source_schema", "")).strip().lower() == "bronze"
        ]

        rename_map: Dict[str, str] = {}
        approved_columns: List[str] = []
        type_casts: Dict[str, str] = {}
        null_strategies: Dict[str, str] = {}
        text_columns: List[str] = []
        date_columns: List[str] = []

        for rule in relevant_rules:
            source_col = rule.get("source_column", "")
            target_col = rule.get("target_column", "")
            if not source_col or not target_col:
                continue

            if source_col in df.columns and source_col != target_col:
                rename_map[source_col] = target_col

            approved_columns.append(target_col)
            transformation_type = str(rule.get("transformation_type", "")).lower()
            transformation_logic = str(rule.get("transformation_logic", "")).lower()

            if "date" in transformation_type or "date" in transformation_logic:
                date_columns.append(target_col)
                type_casts[target_col] = "date"
            elif "int" in transformation_type or "float" in transformation_type or "numeric" in transformation_logic:
                type_casts[target_col] = "numeric"
            elif "text" in transformation_type or "lower" in transformation_logic or "upper" in transformation_logic:
                text_columns.append(target_col)

            if "fill" in transformation_logic or "mean" in transformation_logic or "median" in transformation_logic or "mode" in transformation_logic:
                null_strategies[target_col] = transformation_logic

        if rename_map:
            df = df.rename(columns=rename_map)

        for col in df.columns:
            if col in type_casts and type_casts[col] == "numeric":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if col in type_casts and type_casts[col] == "date":
                df[col] = _standardize_date(df[col])

        for col in df.columns:
            if col in null_strategies:
                strategy = null_strategies[col]
                if strategy and col in df.columns:
                    if "mean" in strategy and pd.api.types.is_numeric_dtype(df[col]):
                        df[col].fillna(df[col].mean(), inplace=True)
                    elif "median" in strategy and pd.api.types.is_numeric_dtype(df[col]):
                        df[col].fillna(df[col].median(), inplace=True)
                    elif "mode" in strategy:
                        df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else df[col].fillna(""), inplace=True)
                    elif "constant" in strategy:
                        df[col].fillna(0 if pd.api.types.is_numeric_dtype(df[col]) else "", inplace=True)
                    else:
                        df[col].fillna("" if not pd.api.types.is_numeric_dtype(df[col]) else 0, inplace=True)

        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = _standardize_text(df[col])

        df = df.drop_duplicates()

        if df.shape[0] > 0:
            pk_name = f"pk_{file_stem}_silver_id"
            df.insert(0, pk_name, range(1, len(df) + 1))

        if approved_columns:
            approved_columns_with_pk = [f"pk_{file_stem}_silver_id"] + approved_columns
            df = df[[col for col in approved_columns_with_pk if col in df.columns]]

        output_path = SILVER_DIR / f"{file_stem}_silver.parquet"
        df.to_parquet(output_path, index=False, engine="pyarrow")
        output_paths.append(str(output_path))

    return output_paths


def _make_silver_tools(input_files: Sequence[str], sttm_path: str, run_id: str):
    def inspect_task_tool() -> str:
        return json.dumps(_inspect_task(input_files, sttm_path), indent=2)

    def silver_ingestion_tool() -> str:
        return json.dumps(_apply_silver_rules(input_files, sttm_path, run_id), indent=2)

    return inspect_task_tool, silver_ingestion_tool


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
            print("Could not initialize GitHub LLM silver agent:", exc)
            raise RuntimeError(f"Could not initialize GitHub LLM{exc}") from exc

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


def _create_silver_agent(input_files: Sequence[str], sttm_path: str, run_id: str):
    inspect_task_tool, silver_ingestion_tool = _make_silver_tools(input_files, sttm_path, run_id)
    tools = [
        {"name": "inspect_task_tool", "func": inspect_task_tool, "description": "Preview task and STTM rules."},
        {"name": "silver_ingestion_tool", "func": silver_ingestion_tool, "description": "Execute Silver ingestion rules."},
    ]

    @tool
    def inspect_task() -> str:
        """Preview task and STTM rules."""
        return inspect_task_tool()

    @tool
    def silver_ingestion() -> str:
        """Execute Bronze ingestion rules."""
        return silver_ingestion_tool()
    
    llm = _make_llm()
    return create_react_agent(
        model=llm,
        tools=[inspect_task, silver_ingestion],
        prompt=SILVER_AGENT_PROMPT,
    )
    # return create_react_agent(
    #     llm=llm,
    #     tools=tools,
    #     system_prompt=SILVER_AGENT_PROMPT,
    #     verbose=False,
    # )


def execute_silver(input_files: Sequence[str], sttm_path: str, run_id: str, task_description: str) -> List[str]:
    trace = AgentTrace(agent_name="silver_agent", run_id=run_id)
    audit = AuditLogger(run_id=run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path, task_description=task_description)
    audit.log(agent="silver_agent", action="start_silver_execution", input_files=input_files, sttm_path=sttm_path)

    inspect_task_tool, silver_ingestion_tool = _make_silver_tools(input_files, sttm_path, run_id)
    output_paths: List[str] = []

    try:
        agent = _create_silver_agent(input_files, sttm_path, run_id)
        try:
            _ = agent.run(task_description)
        except Exception:
            pass

        inspection = json.loads(inspect_task_tool())
        audit.log(agent="silver_agent", action="inspect_task", inspection=inspection)

        output_paths = json.loads(silver_ingestion_tool())
        audit.log(agent="silver_agent", action="silver_ingestion", output_paths=output_paths)

        trace.set_output(output_paths=output_paths)
        trace.complete(status="success")
        audit.log(agent="silver_agent", action="complete_silver_execution", status="success")
    except Exception as error:
        trace.fail(error)
        audit.log(agent="silver_agent", action="silver_execution_failed", error=str(error))
        output_paths = []

    return output_paths
