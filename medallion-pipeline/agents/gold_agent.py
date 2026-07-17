from __future__ import annotations

import csv
import json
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
    GOLD_DIR,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from core.observability import AgentTrace


GOLD_AGENT_PROMPT = (
    "You MUST call both tools: inspect_task_tool then gold_ingestion_tool. "
    "Don't just plan - actually execute by calling the tool. "
    "Planning without executing is FAILURE."
)


def _inspect_task(input_files: Sequence[str], sttm_path: str) -> Dict[str, Any]:
    inspection: Dict[str, Any] = {"files": [], "sttm_rules": {}, "grouped_by_target": {}}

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
                rules = [row for row in reader]
                inspection["sttm_rules"] = rules
                grouped: Dict[str, List[Dict[str, Any]]] = {}
                for row in rules:
                    target_table = row.get("target_table", "unknown")
                    grouped.setdefault(target_table, []).append(row)
                inspection["grouped_by_target"] = grouped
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


def _group_rules_by_target(rules: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rules:
        target_table = row.get("target_table", "default")
        grouped.setdefault(target_table, []).append(row)
    return grouped


def _apply_gold_rules(input_files: Sequence[str], sttm_path: str, run_id: str) -> List[str]:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    rules = _load_sttm_rules(sttm_path)
    grouped_rules = _group_rules_by_target(rules)
    output_paths: List[str] = []

    source_frames: Dict[str, pd.DataFrame] = {}
    for file_path in input_files:
        path_obj = Path(file_path)
        if not path_obj.exists():
            continue
        try:
            source_frames[path_obj.stem] = pd.read_parquet(path_obj, engine="pyarrow")
        except Exception:
            continue

    for target_table, target_rules in grouped_rules.items():
        if not target_rules:
            continue

        source_table_names = list({row.get("source_table", "") for row in target_rules if row.get("source_table")})
        if not source_table_names:
            continue

        base_table_name = source_table_names[0]
        df = source_frames.get(base_table_name)
        if df is None:
            continue

        for join_table_name in source_table_names[1:]:
            join_df = source_frames.get(join_table_name)
            if join_df is None:
                continue
            common_keys = [col for col in df.columns if col.endswith("_id") and col in join_df.columns]
            if not common_keys:
                common_keys = [col for col in join_df.columns if col.endswith("_id") and col in df.columns]
            if common_keys:
                join_key = common_keys[0]
                df = df.merge(join_df, on=join_key, how="outer", suffixes=("", f"_{join_table_name}"))
            else:
                df = df.merge(join_df, left_index=True, right_index=True, how="outer", suffixes=("", f"_{join_table_name}"))

        rename_map: Dict[str, str] = {}
        approved_columns: List[str] = [f"pk_gold_id"]
        aggregations: Dict[str, str] = {}

        for rule in target_rules:
            source_col = rule.get("source_column", "")
            target_col = rule.get("target_column", "")
            transformation_type = str(rule.get("transformation_type", "")).lower()
            transformation_logic = str(rule.get("transformation_logic", "")).lower()

            if source_col and target_col:
                if source_col in df.columns and source_col != target_col:
                    rename_map[source_col] = target_col
                approved_columns.append(target_col)

                if transformation_type in {"aggregate", "sum", "avg", "average", "count", "max", "min"}:
                    aggregations[target_col] = transformation_type
                elif "sum" in transformation_logic:
                    aggregations[target_col] = "sum"
                elif "avg" in transformation_logic or "average" in transformation_logic:
                    aggregations[target_col] = "avg"
                elif "count" in transformation_logic:
                    aggregations[target_col] = "count"
                elif "max" in transformation_logic:
                    aggregations[target_col] = "max"
                elif "min" in transformation_logic:
                    aggregations[target_col] = "min"

        if rename_map:
            df = df.rename(columns=rename_map)

        if aggregations:
            group_cols = [col for col in df.columns if col.endswith("_id")]
            if not group_cols:
                group_cols = [col for col in df.columns if col.startswith("pk_")]
            if group_cols:
                agg_map: Dict[str, Any] = {}
                for target_col, agg_type in aggregations.items():
                    if target_col in df.columns:
                        if agg_type in {"sum", "count", "max", "min"}:
                            agg_map[target_col] = agg_type
                        elif agg_type == "avg":
                            agg_map[target_col] = "mean"
                if agg_map:
                    df = df.groupby(group_cols, dropna=False, as_index=False).agg(agg_map)

        df = df.drop_duplicates()

        pk_name = "pk_gold_id"
        if pk_name not in df.columns:
            df.insert(0, pk_name, range(1, len(df) + 1))
        else:
            existing = df.pop(pk_name)
            df.insert(0, pk_name, existing)

        approved_columns = [col for col in approved_columns if col in df.columns]
        if approved_columns:
            df = df[[col for col in approved_columns if col in df.columns]]

        output_path = GOLD_DIR / f"{target_table}.parquet"
        df.to_parquet(output_path, index=False, engine="pyarrow")
        output_paths.append(str(output_path))

    return output_paths


def _make_gold_tools(input_files: Sequence[str], sttm_path: str, run_id: str):
    def inspect_task_tool() -> str:
        return json.dumps(_inspect_task(input_files, sttm_path), indent=2)

    def gold_ingestion_tool() -> str:
        return json.dumps(_apply_gold_rules(input_files, sttm_path, run_id), indent=2)

    return inspect_task_tool, gold_ingestion_tool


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
            print("Could not initialize GitHub LLM gold agent:", exc)
            raise RuntimeError("Could not initialize GitHub LLM") from exc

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


def _create_gold_agent(input_files: Sequence[str], sttm_path: str, run_id: str):
    inspect_task_tool, gold_ingestion_tool = _make_gold_tools(input_files, sttm_path, run_id)
    tools = [
        {"name": "inspect_task_tool", "func": inspect_task_tool, "description": "Preview task and STTM rules."},
        {"name": "gold_ingestion_tool", "func": gold_ingestion_tool, "description": "Execute Gold ingestion rules."},
    ]

    @tool
    def inspect_task() -> str:
        """Preview task and STTM rules."""
        return inspect_task_tool()

    @tool
    def gold_ingestion() -> str:
        """Execute Gold ingestion rules."""
        return gold_ingestion_tool()
    llm = _make_llm()
    return create_react_agent(
        model=llm,
        tools=[inspect_task, gold_ingestion],
        prompt=GOLD_AGENT_PROMPT,
    )
    return create_react_agent(
        llm=llm,
        tools=tools,
        system_prompt=GOLD_AGENT_PROMPT
    )


def execute_gold(input_files: Sequence[str], sttm_path: str, run_id: str, task_description: str) -> List[str]:
    trace = AgentTrace(agent_name="gold_agent", run_id=run_id)
    audit = AuditLogger(run_id=run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path, task_description=task_description)
    audit.log(agent="gold_agent", action="start_gold_execution", input_files=input_files, sttm_path=sttm_path)

    inspect_task_tool, gold_ingestion_tool = _make_gold_tools(input_files, sttm_path, run_id)
    output_paths: List[str] = []

    try:
        agent = _create_gold_agent(input_files, sttm_path, run_id)
        try:
            _ = agent.run(task_description)
        except Exception:
            pass

        inspection = json.loads(inspect_task_tool())
        audit.log(agent="gold_agent", action="inspect_task", inspection=inspection)

        output_paths = json.loads(gold_ingestion_tool())
        audit.log(agent="gold_agent", action="gold_ingestion", output_paths=output_paths)

        trace.set_output(output_paths=output_paths)
        trace.complete(status="success")
        audit.log(agent="gold_agent", action="complete_gold_execution", status="success")
    except Exception as error:
        trace.fail(error)
        audit.log(agent="gold_agent", action="gold_execution_failed", error=str(error))
        output_paths = []

    return output_paths
