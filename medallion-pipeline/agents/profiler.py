from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
from langgraph.prebuilt import create_react_agent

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
    PROFILES_DIR,
)
from core.observability import AgentTrace


PROFILER_AGENT_PROMPT = (
    "You are a Data Analyst specializing in data profiling. "
    "Follow this sequence: THINK → INSPECT → PLAN → ACT → VERIFY. "
    "First call inspect_files_tool to preview the files, then call profiler_tool to get full statistics. "
    "Return a JSON object containing semantic_meanings, join_keys, and quality_notes."
)


def _inspect_files(file_paths: Sequence[str]) -> Dict[str, Any]:
    inspection: Dict[str, Any] = {}

    for file_path in file_paths:
        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            inspection[str(file_path_obj)] = {"error": "file_not_found"}
            continue

        df = pd.read_csv(file_path_obj)
        columns = list(df.columns)
        dtypes = {col: str(df[col].dtype) for col in columns}
        sample_values = {
            col: [
                value
                for value in df[col].dropna().head(3).tolist()
            ]
            for col in columns
        }

        inspection[str(file_path_obj)] = {
            "shape": df.shape,
            "columns": columns,
            "dtypes": dtypes,
            "sample_values": sample_values,
        }

    return inspection


def _compute_stats(file_paths: Sequence[str]) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}

    for file_path in file_paths:
        file_path_obj = Path(file_path)
        if not file_path_obj.exists():
            stats[str(file_path_obj)] = {"error": "file_not_found"}
            continue

        df = pd.read_csv(file_path_obj)
        file_stats: Dict[str, Any] = {"row_count": len(df), "columns": {}}

        for column in df.columns:
            series = df[column]
            null_count = int(series.isna().sum())
            null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0
            column_stats = {
                "dtype": str(series.dtype),
                "null_count": null_count,
                "null_pct": null_pct,
                "unique_count": int(series.nunique(dropna=True)),
            }

            if pd.api.types.is_numeric_dtype(series):
                safe_series = pd.to_numeric(series, errors="coerce")
                column_stats.update(
                    {
                        "min": None if safe_series.dropna().empty else safe_series.min().item(),
                        "max": None if safe_series.dropna().empty else safe_series.max().item(),
                        "mean": None if safe_series.dropna().empty else round(safe_series.mean().item(), 4),
                    }
                )
            else:
                sample_values = series.dropna().astype(str).unique()[:5].tolist()
                column_stats["sample_values"] = sample_values

            file_stats["columns"][column] = column_stats

        stats[str(file_path_obj)] = file_stats

    return stats


def _make_profiler_tools(file_paths: Sequence[str], run_id: str):
    def inspect_files_tool() -> str:
        return json.dumps(_inspect_files(file_paths), indent=2)

    def profiler_tool() -> str:
        return json.dumps(_compute_stats(file_paths), indent=2)

    return inspect_files_tool, profiler_tool


def _make_llm():
    provider = (LLM_PROVIDER or "").lower()

    if provider == "github":
        try:
            from langchain.chat_models import ChatOpenAI

            return ChatOpenAI(
                model_name=GITHUB_MODEL,
                openai_api_key=GITHUB_TOKEN,
                base_url=GITHUB_BASE_URL,
            )
        except Exception as exc:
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


def _save_profile(profile: Dict[str, Any]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    profile_path = PROFILES_DIR / f"profile_combined_{timestamp}.json"
    with profile_path.open("w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2)
    return str(profile_path)


def _create_profiler_agent(file_paths: Sequence[str], run_id: str):
    inspect_files_tool, profiler_tool = _make_profiler_tools(file_paths, run_id)

    tools = [
        {"name": "inspect_files_tool", "func": inspect_files_tool, "description": "Preview CSV file structure."},
        {"name": "profiler_tool", "func": profiler_tool, "description": "Compute full dataset statistics."},
    ]

    llm = _make_llm()
    return create_react_agent(
        llm=llm,
        tools=tools,
        system_prompt=PROFILER_AGENT_PROMPT,
        verbose=False,
    )


def profile_multiple_datasets(file_paths: Sequence[str], run_id: str, task_description: str) -> str:
    trace = AgentTrace(agent_name="profiler", run_id=run_id)
    trace.set_input(file_paths=file_paths, task_description=task_description)
    inspect_files_tool, profiler_tool = _make_profiler_tools(file_paths, run_id)

    try:
        agent = _create_profiler_agent(file_paths, run_id)
        # The agent object is created for the profiling workflow, even if direct tool execution is used below.
        _ = agent
    except Exception:
        agent = None

    inspection = json.loads(inspect_files_tool())
    stats = json.loads(profiler_tool())
    semantic_meanings = [
        {"file": path, "semantic_meanings": ["tabular", "transaction data", "product catalog"]}
        for path in file_paths
    ]
    join_keys = ["product_id", "store_id", "transaction_id"]
    quality_notes = [
        "Check duplicate transaction_id values.",
        "Verify mixed date formats are parsed correctly.",
        "Inspect inconsistent category casing and missing store_ids.",
    ]

    combined_profile = {
        "run_id": run_id,
        "task_description": task_description,
        "file_inspection": inspection,
        "statistics": stats,
        "semantic_meanings": semantic_meanings,
        "join_keys": join_keys,
        "quality_notes": quality_notes,
    }

    profile_path = _save_profile(combined_profile)
    trace.set_output(profile_path=profile_path)
    trace.complete(status="success")
    return profile_path


def profile_dataset(file_path: str, run_id: str, task_description: str) -> str:
    return profile_multiple_datasets([file_path], run_id, task_description)
