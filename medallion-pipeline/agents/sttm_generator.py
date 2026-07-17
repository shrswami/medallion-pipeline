from __future__ import annotations

import csv
import json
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
    STTM_DIR,
)
from core.observability import AgentTrace


STTM_AGENT_PROMPT = (
    "You generate STTM rules for Bronze, Silver, or Gold layers. "
    "First call inspect_context_tool, then call the appropriate generation tool ONCE. "
    "For Bronze: map every column, add metadata (_load_timestamp, _source_file). "
    "For Silver: add a surrogate key first, then cleansing rules. "
    "For Gold: add a surrogate key first, then joins/aggregations. "
    "Return the path to the generated STTM CSV file."
)


def _prepare_bronze_context(profile_path: str) -> Dict[str, Any]:
    profile_file = Path(profile_path)
    context: Dict[str, Any] = {"profile_path": str(profile_file), "files": []}
    if not profile_file.exists():
        raise FileNotFoundError("profile_not_found")

    with profile_file.open("r", encoding="utf-8") as file:
        profile = json.load(file)

    for file_path, file_info in profile.get("file_inspection", {}).items():
        context["files"].append(
            {
                "file_path": file_path,
                "shape": file_info.get("shape"),
                "columns": file_info.get("columns"),
                "dtypes": file_info.get("dtypes"),
            }
        )

    return context


def _prepare_silver_context(bronze_paths: Sequence[str], bronze_sttm_path: str) -> Dict[str, Any]:
    context: Dict[str, Any] = {
        "bronze_paths": [str(Path(path)) for path in bronze_paths],
        "approved_columns": [],
        "bronze_columns": {},
    }

    for path in bronze_paths:
        path_obj = Path(path)
        if not path_obj.exists():
            continue
        try:
            df = pd.read_parquet(path_obj, engine="pyarrow")
            context["bronze_columns"][path_obj.stem] = list(df.columns)
        except Exception:
            context["bronze_columns"][path_obj.stem] = []

    sttm_file = Path(bronze_sttm_path)
    if sttm_file.exists():
        try:
            with sttm_file.open("r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    source_col = row.get("source_column")
                    transformation = row.get("transformation_type", "").lower()
                    if source_col and transformation != "ignore":
                        context["approved_columns"].append(source_col)
        except Exception:
            pass

    return context


def _prepare_gold_context(silver_paths: Sequence[str], silver_sttm_path: str) -> Dict[str, Any]:
    context: Dict[str, Any] = {
        "silver_paths": [str(Path(path)) for path in silver_paths],
        "silver_columns": {},
        "approved_columns": [],
    }

    for path in silver_paths:
        path_obj = Path(path)
        if not path_obj.exists():
            continue
        try:
            df = pd.read_parquet(path_obj, engine="pyarrow")
            context["silver_columns"][path_obj.stem] = list(df.columns)
        except Exception:
            context["silver_columns"][path_obj.stem] = []

    sttm_file = Path(silver_sttm_path)
    if sttm_file.exists():
        try:
            with sttm_file.open("r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    source_col = row.get("source_column")
                    transformation = row.get("transformation_type", "").lower()
                    if source_col and transformation != "ignore":
                        context["approved_columns"].append(source_col)
        except Exception:
            pass

    return context


def _make_sttm_tools(
    layer: str,
    profile_path: str | None = None,
    bronze_paths: Sequence[str] | None = None,
    bronze_sttm_path: str | None = None,
    silver_paths: Sequence[str] | None = None,
    silver_sttm_path: str | None = None,
    business_intent: str | None = None,
    run_id: str | None = None,
):
    context: Dict[str, Any]
    layer = layer.lower()

    if layer == "bronze":
        context = _prepare_bronze_context(profile_path or "")
    elif layer == "silver":
        context = _prepare_silver_context(bronze_paths or [], bronze_sttm_path or "")
    elif layer == "gold":
        context = _prepare_gold_context(silver_paths or [], silver_sttm_path or "")
    else:
        context = {"error": "invalid_layer"}

    def inspect_context_tool() -> str:
        return json.dumps(context, indent=2)

    def _save_sttm(rows: List[Dict[str, Any]], filename: str) -> str:
        STTM_DIR.mkdir(parents=True, exist_ok=True)
        sttm_path = STTM_DIR / filename
        fieldnames = [
            "source_schema",
            "source_table",
            "source_column",
            "target_schema",
            "target_table",
            "target_column",
            "transformation_type",
            "transformation_logic",
        ]
        with sttm_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return str(sttm_path)

    def generate_bronze_sttm_tool() -> str:
        rows: List[Dict[str, Any]] = []
        for file_info in context.get("files", []):
            source_table = Path(file_info["file_path"]).stem
            for column in file_info.get("columns", []):
                rows.append(
                    {
                        "source_schema": "landing",
                        "source_table": source_table,
                        "source_column": column,
                        "target_schema": "bronze",
                        "target_table": source_table,
                        "target_column": column,
                        "transformation_type": "direct_map",
                        "transformation_logic": f"copy {column} from source",
                    }
                )
            rows.append(
                {
                    "source_schema": "landing",
                    "source_table": source_table,
                    "source_column": "_source_file",
                    "target_schema": "bronze",
                    "target_table": source_table,
                    "target_column": "_source_file",
                    "transformation_type": "metadata",
                    "transformation_logic": "store input file name",
                }
            )
            rows.append(
                {
                    "source_schema": "landing",
                    "source_table": source_table,
                    "source_column": "_load_timestamp",
                    "target_schema": "bronze",
                    "target_table": source_table,
                    "target_column": "_load_timestamp",
                    "transformation_type": "metadata",
                    "transformation_logic": "capture current timestamp",
                }
            )

        filename = f"bronze_sttm_{run_id or datetime.now().strftime('%Y%m%d%H%M%S')}.csv"
        return _save_sttm(rows, filename)

    def generate_silver_sttm_tool() -> str:
        rows: List[Dict[str, Any]] = []
        for path_str, columns in context.get("bronze_columns", {}).items():
            source_table = Path(path_str).stem
            rows.append(
                {
                    "source_schema": "bronze",
                    "source_table": source_table,
                    "source_column": "record_id",
                    "target_schema": "silver",
                    "target_table": source_table,
                    "target_column": "record_id",
                    "transformation_type": "surrogate_key",
                    "transformation_logic": "generate unique surrogate key",
                }
            )
            approved_columns = context.get("approved_columns") or columns
            for column in approved_columns:
                logic = "copy value"
                column_type = "direct_map"
                if column.lower() in ["category", "product_name", "store_name"]:
                    column_type = "cleanse"
                    logic = f"trim and standardize casing for {column}"
                rows.append(
                    {
                        "source_schema": "bronze",
                        "source_table": source_table,
                        "source_column": column,
                        "target_schema": "silver",
                        "target_table": source_table,
                        "target_column": column,
                        "transformation_type": column_type,
                        "transformation_logic": logic,
                    }
                )

        filename = f"silver_sttm_{run_id or datetime.now().strftime('%Y%m%d%H%M%S')}.csv"
        return _save_sttm(rows, filename)

    def generate_gold_sttm_tool() -> str:
        rows: List[Dict[str, Any]] = []
        for path_str, columns in context.get("silver_columns", {}).items():
            source_table = Path(path_str).stem
            rows.append(
                {
                    "source_schema": "silver",
                    "source_table": source_table,
                    "source_column": "record_id",
                    "target_schema": "gold",
                    "target_table": source_table,
                    "target_column": "record_id",
                    "transformation_type": "surrogate_key",
                    "transformation_logic": "preserve surrogate key for gold layer",
                }
            )
            for column in columns:
                if column in ("record_id", "_source_file", "_load_timestamp"):
                    continue
                rows.append({
                    "source_schema": "silver", "source_table": source_table,
                    "source_column": column,
                    "target_schema": "gold", "target_table": source_table,
                    "target_column": column,
                    "transformation_type": "direct_map",
                    "transformation_logic": "copy value to gold",
                })
            if business_intent:
                numeric_like = [c for c in columns if c in ("standard_price", "quantity", "total_amount", "sales_amount")]
                for metric_col in numeric_like:
                    rows.append({
                        "source_schema": "silver", "source_table": source_table,
                        "source_column": metric_col,
                        "target_schema": "gold", "target_table": "analytics",
                        "target_column": f"total_{metric_col}",
                        "transformation_type": "aggregate",
                        "transformation_logic": f"sum {metric_col} by product/category",
                    })
                # rows.append(
                #     {
                #         "source_schema": "silver",
                #         "source_table": source_table,
                #         "source_column": "product_id",
                #         "target_schema": "gold",
                #         "target_table": "analytics",
                #         "target_column": "product_id",
                #         "transformation_type": "join",
                #         "transformation_logic": "join product dimension on product_id",
                #     }
                # )
                # rows.append(
                #     {
                #         "source_schema": "silver",
                #         "source_table": source_table,
                #         "source_column": "quantity",
                #         "target_schema": "gold",
                #         "target_table": "analytics",
                #         "target_column": "total_quantity",
                #         "transformation_type": "aggregate",
                #         "transformation_logic": "sum quantity by product and region",
                #     }
                # )
                # rows.append(
                #     {
                #         "source_schema": "silver",
                #         "source_table": source_table,
                #         "source_column": "total_amount",
                #         "target_schema": "gold",
                #         "target_table": "analytics",
                #         "target_column": "total_sales",
                #         "transformation_type": "aggregate",
                #         "transformation_logic": "sum total_amount by product and region",
                #     }
                # )
            else:
                for column in columns:
                    rows.append(
                        {
                            "source_schema": "silver",
                            "source_table": source_table,
                            "source_column": column,
                            "target_schema": "gold",
                            "target_table": source_table,
                            "target_column": column,
                            "transformation_type": "direct_map",
                            "transformation_logic": "copy value to gold",
                        }
                    )

        filename = f"gold_sttm_{run_id or datetime.now().strftime('%Y%m%d%H%M%S')}.csv"
        return _save_sttm(rows, filename)

    return {
        "inspect_context_tool": inspect_context_tool,
        "generate_bronze_sttm_tool": generate_bronze_sttm_tool,
        "generate_silver_sttm_tool": generate_silver_sttm_tool,
        "generate_gold_sttm_tool": generate_gold_sttm_tool,
    }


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


def _run_sttm_agent(layer: str, run_id: str, task_description: str, **tool_kwargs) -> str:
    tools = _make_sttm_tools(layer, run_id=run_id, **tool_kwargs)

    if not LLM_PROVIDER:
        if layer == "bronze":
            return tools["generate_bronze_sttm_tool"]()
        if layer == "silver":
            return tools["generate_silver_sttm_tool"]()
        if layer == "gold":
            return tools["generate_gold_sttm_tool"]()

    try:
        llm = _make_llm()
    except Exception:
        if layer == "bronze":
            return tools["generate_bronze_sttm_tool"]()
        if layer == "silver":
            return tools["generate_silver_sttm_tool"]()
        if layer == "gold":
            return tools["generate_gold_sttm_tool"]()

    agent_tools = [
        {"name": name, "func": func, "description": f"Tool for {name}."}
        for name, func in tools.items()
    ]
    agent = create_react_agent(
        llm=llm,
        tools=agent_tools,
        system_prompt=STTM_AGENT_PROMPT,
        verbose=False,
    )

    sttm_path = ""
    try:
        if hasattr(agent, "run"):
            _ = agent.run(task_description)
    except Exception:
        pass

    if layer == "bronze":
        sttm_path = tools["generate_bronze_sttm_tool"]()
    elif layer == "silver":
        sttm_path = tools["generate_silver_sttm_tool"]()
    elif layer == "gold":
        sttm_path = tools["generate_gold_sttm_tool"]()
    return sttm_path


def generate_bronze_sttm(profile_path: str, run_id: str, task_description: str) -> str:
    trace = AgentTrace(agent_name="sttm_generator", run_id=run_id)
    trace.set_input(profile_path=profile_path, task_description=task_description)
    sttm_path = _run_sttm_agent(
        "bronze",
        run_id,
        task_description,
        profile_path=profile_path,
    )
    trace.set_output(sttm_path=sttm_path)
    trace.complete(status="success")
    return sttm_path


def generate_silver_sttm(bronze_output_paths: Sequence[str], bronze_sttm_path: str, run_id: str, task_description: str) -> str:
    trace = AgentTrace(agent_name="sttm_generator", run_id=run_id)
    trace.set_input(
        bronze_output_paths=bronze_output_paths,
        bronze_sttm_path=bronze_sttm_path,
        task_description=task_description,
    )
    sttm_path = _run_sttm_agent(
        "silver",
        run_id,
        task_description,
        bronze_paths=bronze_output_paths,
        bronze_sttm_path=bronze_sttm_path,
    )
    trace.set_output(sttm_path=sttm_path)
    trace.complete(status="success")
    return sttm_path


def generate_gold_sttm(
    silver_output_paths: Sequence[str],
    silver_sttm_path: str,
    business_intent: str,
    run_id: str,
    task_description: str,
) -> str:
    trace = AgentTrace(agent_name="sttm_generator", run_id=run_id)
    trace.set_input(
        silver_output_paths=silver_output_paths,
        silver_sttm_path=silver_sttm_path,
        business_intent=business_intent,
        task_description=task_description,
    )
    sttm_path = _run_sttm_agent(
        "gold",
        run_id,
        task_description,
        silver_paths=silver_output_paths,
        silver_sttm_path=silver_sttm_path,
        business_intent=business_intent,
    )
    trace.set_output(sttm_path=sttm_path)
    trace.complete(status="success")
    return sttm_path
