from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import duckdb
import pandas as pd
import plotly.express as px
from langgraph.prebuilt import create_react_agent

from core.config import (
    GITHUB_BASE_URL,
    GITHUB_MODEL,
    GITHUB_TOKEN,
    GEMINI_MODEL,
    GOLD_DIR,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    REPORTS_DIR,
)
from core.observability import AgentTrace


REPORTER_AGENT_PROMPT = (
    "Call tools in order: inspect_gold_tables_tool -> load_gold_data_tool -> execute_query_tool -> submit_analysis_tool. "
    "After query results, submit analysis JSON with direct_answer, charts, detailed_analysis. "
    "Chart spec format: type, title, x_column, y_column."
)


def _inspect_gold_tables(gold_files: Sequence[str]) -> Dict[str, Any]:
    inspection: Dict[str, Any] = {"tables": []}

    for file_path in gold_files:
        path_obj = Path(file_path)
        if not path_obj.exists():
            inspection["tables"].append({"file": str(path_obj), "error": "not_found"})
            continue

        df = pd.read_parquet(path_obj, engine="pyarrow")
        inspection["tables"].append(
            {
                "file": str(path_obj),
                "table_name": path_obj.stem,
                "schema": {col: str(df[col].dtype) for col in df.columns},
                "sample_rows": df.head(3).to_dict(orient="records"),
            }
        )

    return inspection


def generate_chart_from_spec(df: pd.DataFrame, chart_spec: Dict[str, str], chart_id: str) -> str:
    chart_type = chart_spec.get("type", "bar").lower()
    title = chart_spec.get("title", "Chart")
    x_column = chart_spec.get("x_column")
    y_column = chart_spec.get("y_column")

    try:
        if chart_type == "bar":
            fig = px.bar(df, x=x_column, y=y_column, title=title)
        elif chart_type == "line":
            fig = px.line(df, x=x_column, y=y_column, title=title)
        elif chart_type == "pie":
            fig = px.pie(df, names=x_column, values=y_column, title=title)
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x_column, y=y_column, title=title)
        else:
            fig = px.bar(df, x=x_column, y=y_column, title=title)
    except Exception:
        return f"<div id='{chart_id}' class='chart-error'>Chart unavailable</div>"
    
    return fig.to_html(full_html=False, include_plotlyjs=True, div_id=chart_id)
    # return fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=chart_id)


def _make_reporter_tools(gold_files: Sequence[str], run_id: str):
    scratchpad: Dict[str, Any] = {}
    conn = duckdb.connect(database=":memory:")

    def inspect_gold_tables_tool() -> str:
        return json.dumps(_inspect_gold_tables(gold_files), indent=2)

    def load_gold_data_tool() -> str:
        tables: List[Dict[str, Any]] = []
        for file_path in gold_files:
            path_obj = Path(file_path)
            if not path_obj.exists():
                continue
            table_name = path_obj.stem
            normalized = path_obj.as_posix().replace("'", "''")
            conn.execute(f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_parquet('{normalized}')")
            result = conn.execute(f"DESCRIBE {table_name}").fetchall()
            tables.append(
                {
                    "table_name": table_name,
                    "columns": [row[0] for row in result],
                }
            )
        return json.dumps({"loaded_tables": tables}, indent=2)

    def execute_query_tool(sql_query: str) -> str:
        try:
            df = conn.execute(sql_query).df()
            return json.dumps(
                {
                    "columns": list(df.columns),
                    "rows": df.head(100).to_dict(orient="records"),
                    "row_count": len(df),
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"error": str(exc)}, indent=2)

    def submit_analysis_tool(analysis_json: str) -> str:
        try:
            analysis = json.loads(analysis_json)
        except Exception:
            analysis = {"raw": analysis_json}
        scratchpad["analysis"] = analysis
        return json.dumps({"stored": True}, indent=2)

    return {
        "inspect_gold_tables_tool": inspect_gold_tables_tool,
        "load_gold_data_tool": load_gold_data_tool,
        "execute_query_tool": execute_query_tool,
        "submit_analysis_tool": submit_analysis_tool,
        "scratchpad": scratchpad,
        "connection": conn,
    }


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


def _render_report(
    business_intent: str,
    sql_query: str,
    direct_answer: str,
    charts_html: List[str],
    detailed_analysis: str,
) -> str:
    chart_blocks = "\n".join(charts_html)
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Retail Analytics Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background: #f5f7fb; color: #1f2937; }}
    .hero {{ background: linear-gradient(135deg, #2563eb, #06b6d4); color: white; padding: 40px 30px; }}
    .container {{ max-width: 1100px; margin: 0 auto; padding: 30px; }}
    .section {{ background: white; border-radius: 18px; box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08); margin-bottom: 24px; padding: 28px; }}
    h1, h2, h3 {{ margin-top: 0; }}
    pre {{ background: #0f172a; color: #f8fafc; padding: 16px; border-radius: 12px; overflow-x: auto; }}
    .chart-card {{ margin-bottom: 24px; }}
    footer {{ text-align: center; color: #64748b; padding: 24px 0; }}
  </style>
</head>
<body>
  <div class="hero">
    <div class="container">
      <h1>Retail Analytics Report</h1>
      <p>Business question: <strong>{business_intent}</strong></p>
    </div>
  </div>
  <div class="container">
    <div class="section">
      <h2>Direct Answer</h2>
      <p>{direct_answer}</p>
    </div>
    <div class="section">
      <h2>Approach</h2>
      <pre>{sql_query}</pre>
    </div>
    <div class="section">
      <h2>Charts</h2>
      {chart_blocks}
    </div>
    <div class="section">
      <h2>Detailed Analysis</h2>
      <p>{detailed_analysis}</p>
    </div>
  </div>
  <footer>
    Generated by IDAMP
  </footer>
</body>
</html>
"""
    return html


def _save_report(html: str, analysis: Dict[str, Any], run_id: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = run_id if run_id else Path(str(REPORTS_DIR)).stem
    html_path = REPORTS_DIR / f"report_{timestamp}.html"
    json_path = REPORTS_DIR / f"report_{timestamp}.json"
    with html_path.open("w", encoding="utf-8") as file:
        file.write(html)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=2)
    return str(html_path)


def generate_report(
    gold_files: Sequence[str],
    business_intent: str,
    run_id: str,
    task_description: str,
) -> str:
    trace = AgentTrace(agent_name="reporter", run_id=run_id)
    trace.set_input(gold_files=gold_files, business_intent=business_intent, task_description=task_description)

    tools = _make_reporter_tools(gold_files, run_id)
    inspect_tool = tools["inspect_gold_tables_tool"]
    load_tool = tools["load_gold_data_tool"]
    query_tool = tools["execute_query_tool"]
    submit_tool = tools["submit_analysis_tool"]
    scratchpad = tools["scratchpad"]
    conn = tools["connection"]
    print("entered report generation")
    try:
        from langchain_core.tools import tool

        @tool
        def inspect_gold_tables_tool() -> str:
            """Preview Gold table schemas."""
            return inspect_tool()

        @tool
        def load_gold_data_tool() -> str:
            """Load Gold Parquet files into DuckDB."""
            return load_tool()

        @tool
        def execute_query_tool(sql_query: str) -> str:
            """Run SQL against Gold tables."""
            return query_tool(sql_query)

        @tool
        def submit_analysis_tool(analysis_json: str) -> str:
            """Store the final analysis JSON with direct_answer, sql_query, charts, detailed_analysis."""
            return submit_tool(analysis_json)

        try:
            agent = create_react_agent(
                model=_make_llm(),
                tools=[inspect_gold_tables_tool, load_gold_data_tool, execute_query_tool, submit_analysis_tool],
                prompt=REPORTER_AGENT_PROMPT,
            )
            agent.invoke({"messages": [{"role": "user", "content": task_description}]})
        except Exception as agent_error:
            print(agent_error)  # log via audit if you have an AuditLogger instance here
        # agent = create_react_agent(
        #     llm=_make_llm(),
        #     tools=[
        #         {"name": "inspect_gold_tables_tool", "func": inspect_tool, "description": "Preview Gold table schemas."},
        #         {"name": "load_gold_data_tool", "func": load_tool, "description": "Load Gold Parquet files into DuckDB."},
        #         {"name": "execute_query_tool", "func": query_tool, "description": "Run SQL against Gold tables."},
        #         {"name": "submit_analysis_tool", "func": submit_tool, "description": "Store the final analysis."},
        #     ],
        #     system_prompt=REPORTER_AGENT_PROMPT,
        #     verbose=False,
        # )
        # try:
        #     _ = agent.run(task_description)
        # except Exception as e:
        #     print(e)
    except Exception as e:
        print(e)

    inspection = json.loads(inspect_tool())
    load_result = json.loads(load_tool())

    if gold_files:
        # default_table = Path(gold_files[0]).stem
        default_table = Path(gold_files[1]).stem
        fallback_sql = f"SELECT * FROM {default_table} LIMIT 20"
    else:
        fallback_sql = "SELECT 1"
    print(fallback_sql)
    direct_answer = f"Report generated for {business_intent}."
    detailed_analysis = (
        "The report examines Gold layer tables and summarizes the queried results. "
        "Charts show the key metrics for business decisions."
    )
    agent_analysis = scratchpad.get("analysis") 
    if agent_analysis and agent_analysis.get("direct_answer"):
        sql_query = agent_analysis.get("sql_query", fallback_sql)
        direct_answer = agent_analysis["direct_answer"]
        detailed_analysis = agent_analysis.get("detailed_analysis", "")
    else:
        sql_query = fallback_sql
        direct_answer = f"Unable to generate a tailored answer for: {business_intent}. Showing raw Gold data instead."
        detailed_analysis = "Fallback summary — no agent-generated analysis was available for this run."
    query_result = json.loads(query_tool(sql_query))


    charts_html: List[str] = []
    if gold_files and query_result.get("rows"):
        df = pd.DataFrame(query_result["rows"])
        if len(df.columns) >= 2:
            chart_spec = {
                "type": "bar",
                "title": "Sample Gold Data Overview",
                "x_column": df.columns[0],
                "y_column": df.columns[1],
            }
            charts_html.append(generate_chart_from_spec(df, chart_spec, "chart1"))

    analysis = {
        "business_intent": business_intent,
        "task_description": task_description,
        "inspection": inspection,
        "load_result": load_result,
        "query_result": query_result,
        "direct_answer": direct_answer,
        "charts": [
            {
                "type": "bar",
                "title": "Sample Gold Data Overview",
                "x_column": df.columns[0] if gold_files and "rows" in query_result and query_result["rows"] else None,
                "y_column": df.columns[1] if gold_files and "rows" in query_result and len(df.columns) > 1 else None,
            }
        ],
        "detailed_analysis": detailed_analysis,
    }

    submit_tool(json.dumps(analysis))

    html = _render_report(business_intent, sql_query, direct_answer, charts_html, detailed_analysis)
    report_path = _save_report(html, analysis, run_id)

    trace.set_output(report_path=report_path)
    trace.complete(status="success")

    try:
        conn.close()
    except Exception:
        pass

    return report_path
