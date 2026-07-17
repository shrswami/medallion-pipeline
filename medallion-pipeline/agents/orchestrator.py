"""
Orchestrator supervisor agent for the AI-driven medallion pipeline.

Phases:
- Phase 1: Profile data & generate Bronze STTM
- Phase 2: Execute Bronze & generate Silver STTM
- Phase 3: Execute Silver & generate Gold STTM
- Phase 4: Execute Gold & generate Report
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, TypedDict

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from core.audit import AuditLogger
from core.config import LLM_PROVIDER
from core.observability import AgentTrace

from agents.bronze_agent import execute_bronze
from agents.gold_agent import execute_gold
from agents.profiler import profile_dataset, profile_multiple_datasets
from agents.reporter import generate_report
from agents.silver_agent import execute_silver
from agents.sttm_generator import (
    generate_bronze_sttm,
    generate_gold_sttm,
    generate_silver_sttm,
)


class PipelineState(TypedDict):
    run_id: str
    status: str
    uploaded_files: List[str]
    business_intent: str
    profile_path: str
    sttm_bronze_path: str
    sttm_silver_path: str
    sttm_gold_path: str
    bronze_sttm_approved: bool
    silver_sttm_approved: bool
    gold_sttm_approved: bool
    bronze_output_paths: List[str]
    silver_output_paths: List[str]
    gold_output_paths: List[str]
    report_path: str
    error: str


SUPERVISOR_PROMPT = (
    "You coordinate AI agents by calling them as tools. "
    "You will receive TWO STEPS to execute. "
    "Call each tool EXACTLY ONCE. "
    "Verify each tool's output before proceeding. "
    "Each tool is an autonomous agent that handles its own execution."
)


def _make_llm():
    provider = (LLM_PROVIDER or "").lower()

    if provider == "github":
        from langchain.chat_models import ChatOpenAI

        return ChatOpenAI
    if provider == "openai":
        from langchain.chat_models import ChatOpenAI

        return ChatOpenAI
    if provider == "groq":
        from langchain_groq.chat_models import ChatGroq

        return ChatGroq
    if provider == "gemini":
        from langchain.chat_models import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI
    raise RuntimeError("No valid LLM provider configured")


def _invoke_tool(tool_obj: Any, goal: str) -> Any:
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke({"goal": goal})
    if callable(tool_obj):
        return tool_obj(goal)
    if hasattr(tool_obj, "func"):
        return tool_obj.func(goal)
    raise TypeError(f"Unsupported tool object: {type(tool_obj)!r}")


def _make_phase1_tools(uploaded_files: List[str], run_id: str):
    scratchpad: Dict[str, Any] = {}

    @tool
    def profiler_agent_tool(goal: str) -> str:
        """Profile the uploaded files and save a combined profile."""
        print(f"Dispatching profiler_agent_tool for goal: {goal}")
        task_description = f"Profile uploaded files and save combined profile. Goal: {goal}"
        profile_path = profile_multiple_datasets(uploaded_files, run_id, task_description)
        scratchpad["profile_path"] = profile_path
        return json.dumps({"profile_path": profile_path})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Generate the Bronze STTM rules from the profile."""
        print(f"Dispatching sttm_agent_tool for goal: {goal}")
        profile_path = scratchpad.get("profile_path", "")
        task_description = f"Generate Bronze STTM from profile at {profile_path}. Goal: {goal}"
        sttm_path = generate_bronze_sttm(profile_path, run_id, task_description)
        scratchpad["sttm_bronze_path"] = sttm_path
        return json.dumps({"sttm_bronze_path": sttm_path})

    return profiler_agent_tool, sttm_agent_tool, scratchpad


def _make_phase2_tools(uploaded_files: List[str], sttm_bronze_path: str, run_id: str):
    scratchpad: Dict[str, Any] = {}

    @tool
    def bronze_agent_tool(goal: str) -> str:
        """Execute the Bronze ingestion step using the STTM rules."""
        print(f"Dispatching bronze_agent_tool for goal: {goal}")
        task_description = f"Execute Bronze ingestion using STTM {sttm_bronze_path}. Goal: {goal}"
        bronze_output_paths = execute_bronze(uploaded_files, sttm_bronze_path, run_id, task_description)
        scratchpad["bronze_output_paths"] = bronze_output_paths
        return json.dumps({"bronze_output_paths": bronze_output_paths})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Generate the Silver STTM rules from bronze outputs."""
        print(f"Dispatching sttm_agent_tool for goal: {goal}")
        bronze_output_paths = scratchpad.get("bronze_output_paths", [])
        task_description = f"Generate Silver STTM from Bronze outputs. Goal: {goal}"
        sttm_path = generate_silver_sttm(bronze_output_paths, sttm_bronze_path, run_id, task_description)
        scratchpad["sttm_silver_path"] = sttm_path
        return json.dumps({"sttm_silver_path": sttm_path})

    return bronze_agent_tool, sttm_agent_tool, scratchpad


def _make_phase3_tools(bronze_output_paths: List[str], sttm_silver_path: str, business_intent: str, run_id: str):
    scratchpad: Dict[str, Any] = {}

    @tool
    def silver_agent_tool(goal: str) -> str:
        """Execute the Silver transformation step."""
        print(f"Dispatching silver_agent_tool for goal: {goal}")
        task_description = f"Execute Silver ingestion using STTM {sttm_silver_path}. Goal: {goal}"
        silver_output_paths = execute_silver(bronze_output_paths, sttm_silver_path, run_id, task_description)
        scratchpad["silver_output_paths"] = silver_output_paths
        return json.dumps({"silver_output_paths": silver_output_paths})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Generate the Gold STTM rules from silver outputs."""
        print(f"Dispatching sttm_agent_tool for goal: {goal}")
        silver_output_paths = scratchpad.get("silver_output_paths", [])
        task_description = f"Generate Gold STTM from Silver outputs and business intent. Goal: {goal}"
        sttm_path = generate_gold_sttm(silver_output_paths, sttm_silver_path, business_intent, run_id, task_description)
        scratchpad["sttm_gold_path"] = sttm_path
        return json.dumps({"sttm_gold_path": sttm_path})

    return silver_agent_tool, sttm_agent_tool, scratchpad


def _make_phase4_tools(silver_output_paths: List[str], sttm_gold_path: str, business_intent: str, run_id: str):
    scratchpad: Dict[str, Any] = {}

    @tool
    def gold_agent_tool(goal: str) -> str:
        """Execute the Gold transformation step."""
        print(f"Dispatching gold_agent_tool for goal: {goal}")
        task_description = f"Execute Gold ingestion using STTM {sttm_gold_path}. Goal: {goal}"
        gold_output_paths = execute_gold(silver_output_paths, sttm_gold_path, run_id, task_description)
        scratchpad["gold_output_paths"] = gold_output_paths
        return json.dumps({"gold_output_paths": gold_output_paths})

    @tool
    def reporter_agent_tool(goal: str) -> str:
        """Generate the final business report from gold outputs."""
        print(f"Dispatching reporter_agent_tool for goal: {goal}")
        gold_output_paths = scratchpad.get("gold_output_paths", [])
        task_description = f"Generate business report from Gold outputs. Goal: {goal}"
        report_path = generate_report(gold_output_paths, business_intent, run_id, task_description)
        scratchpad["report_path"] = report_path
        return json.dumps({"report_path": report_path})

    return gold_agent_tool, reporter_agent_tool, scratchpad


def _run_supervisor(tools: List[Dict[str, Any]], phase_goal: str, phase_name: str, run_id: str) -> Dict[str, Any]:
    trace = AgentTrace(agent_name="supervisor", run_id=run_id)
    audit = AuditLogger(run_id=run_id)
    audit.log(agent="orchestrator", action=f"start_{phase_name}", phase_goal=phase_goal)

    result: Dict[str, Any] = {"phase_name": phase_name, "messages": []}
    if not LLM_PROVIDER:
        audit.log(agent="orchestrator", action=f"skip_{phase_name}", status="no_llm_provider")
        trace.complete(status="skipped")
        return result

    llm_class = _make_llm()
    agent = create_react_agent(
        llm=llm_class,
        tools=tools,
        system_prompt=SUPERVISOR_PROMPT,
        verbose=False,
    )

    try:
        agent_response = agent.run(phase_goal)
        trace.set_input(phase_goal=phase_goal, phase_name=phase_name)
        trace.set_output(agent_response=agent_response)
        result["response"] = agent_response
        result["messages"] = []
        audit.log(agent="orchestrator", action=f"complete_{phase_name}", response=agent_response)
    except Exception as exc:
        trace.fail(exc)
        audit.log(agent="orchestrator", action=f"fail_{phase_name}", error=str(exc))
        result["error"] = str(exc)
    return result


def run_until_bronze_sttm(uploaded_files: List[str], business_intent: str) -> PipelineState:
    run_id = str(uuid.uuid4())
    state: PipelineState = {
        "run_id": run_id,
        "status": "initialized",
        "uploaded_files": uploaded_files,
        "business_intent": business_intent,
        "profile_path": "",
        "sttm_bronze_path": "",
        "sttm_silver_path": "",
        "sttm_gold_path": "",
        "bronze_sttm_approved": False,
        "silver_sttm_approved": False,
        "gold_sttm_approved": False,
        "bronze_output_paths": [],
        "silver_output_paths": [],
        "gold_output_paths": [],
        "report_path": "",
        "error": "",
    }

    try:
        profiler_tool, sttm_tool, scratchpad = _make_phase1_tools(uploaded_files, run_id)
        tools = [
            {"name": "profiler_agent_tool", "func": profiler_tool, "description": "Profile the uploaded files."},
            {"name": "sttm_agent_tool", "func": sttm_tool, "description": "Generate Bronze STTM rules."},
        ]
        try:
            _run_supervisor(tools, "Profile data and generate Bronze STTM.", "phase1", run_id)
        except Exception as exc:
            state["error"] = str(exc)

        if not scratchpad.get("profile_path"):
            _invoke_tool(profiler_tool, "Profile data and generate Bronze STTM.")
        if not scratchpad.get("sttm_bronze_path"):
            _invoke_tool(sttm_tool, "Generate Bronze STTM")

        state["profile_path"] = scratchpad.get("profile_path", "")
        state["sttm_bronze_path"] = scratchpad.get("sttm_bronze_path", "")

        if not state["profile_path"]:
            state["profile_path"] = profile_multiple_datasets(uploaded_files, run_id, "Profile uploaded files")
        if not state["sttm_bronze_path"]:
            state["sttm_bronze_path"] = generate_bronze_sttm(state["profile_path"], run_id, "Generate Bronze STTM")

        state["status"] = "awaiting_bronze_sttm_approval"
    except Exception as exc:
        state["error"] = str(exc)
        if not state.get("profile_path"):
            state["profile_path"] = profile_multiple_datasets(uploaded_files, run_id, "Profile uploaded files")
        if not state.get("sttm_bronze_path"):
            state["sttm_bronze_path"] = generate_bronze_sttm(state["profile_path"], run_id, "Generate Bronze STTM")
    return state


def run_bronze_to_silver_sttm(state: PipelineState) -> PipelineState:
    state["bronze_sttm_approved"] = True
    try:
        bronze_tool, sttm_tool, scratchpad = _make_phase2_tools(state["uploaded_files"], state["sttm_bronze_path"], state["run_id"])
        tools = [
            {"name": "bronze_agent_tool", "func": bronze_tool, "description": "Execute Bronze layer ingestion."},
            {"name": "sttm_agent_tool", "func": sttm_tool, "description": "Generate Silver STTM rules."},
        ]
        try:
            _run_supervisor(tools, "Execute Bronze ingestion and generate Silver STTM.", "phase2", state["run_id"])
        except Exception as exc:
            state["error"] = str(exc)

        if not scratchpad.get("bronze_output_paths"):
            _invoke_tool(bronze_tool, "Execute Bronze ingestion")
        if not scratchpad.get("sttm_silver_path"):
            _invoke_tool(sttm_tool, "Generate Silver STTM")

        state["bronze_output_paths"] = scratchpad.get("bronze_output_paths", [])
        state["sttm_silver_path"] = scratchpad.get("sttm_silver_path", "")
        state["status"] = "awaiting_silver_sttm_approval"
    except Exception as exc:
        state["error"] = str(exc)
    return state


def run_silver_to_gold_sttm(state: PipelineState) -> PipelineState:
    state["silver_sttm_approved"] = True
    try:
        silver_tool, sttm_tool, scratchpad = _make_phase3_tools(state["bronze_output_paths"], state["sttm_silver_path"], state["business_intent"], state["run_id"])
        tools = [
            {"name": "silver_agent_tool", "func": silver_tool, "description": "Execute Silver layer ingestion."},
            {"name": "sttm_agent_tool", "func": sttm_tool, "description": "Generate Gold STTM rules."},
        ]
        try:
            _run_supervisor(tools, "Execute Silver ingestion and generate Gold STTM.", "phase3", state["run_id"])
        except Exception as exc:
            state["error"] = str(exc)

        if not scratchpad.get("silver_output_paths"):
            _invoke_tool(silver_tool, "Execute Silver ingestion")
        if not scratchpad.get("sttm_gold_path"):
            _invoke_tool(sttm_tool, "Generate Gold STTM")

        state["silver_output_paths"] = scratchpad.get("silver_output_paths", [])
        state["sttm_gold_path"] = scratchpad.get("sttm_gold_path", "")
        state["status"] = "awaiting_gold_sttm_approval"
    except Exception as exc:
        state["error"] = str(exc)
    return state


def run_gold_and_report(state: PipelineState) -> PipelineState:
    state["gold_sttm_approved"] = True
    try:
        gold_tool, reporter_tool, scratchpad = _make_phase4_tools(state["silver_output_paths"], state["sttm_gold_path"], state["business_intent"], state["run_id"])
        tools = [
            {"name": "gold_agent_tool", "func": gold_tool, "description": "Execute Gold layer ingestion."},
            {"name": "reporter_agent_tool", "func": reporter_tool, "description": "Generate the final business report."},
        ]
        try:
            _run_supervisor(tools, "Execute Gold ingestion and generate the final report.", "phase4", state["run_id"])
        except Exception as exc:
            state["error"] = str(exc)

        if not scratchpad.get("gold_output_paths"):
            _invoke_tool(gold_tool, "Execute Gold ingestion")
        if not scratchpad.get("report_path"):
            _invoke_tool(reporter_tool, "Generate final report")

        state["gold_output_paths"] = scratchpad.get("gold_output_paths", [])
        state["report_path"] = scratchpad.get("report_path", "")
        state["status"] = "completed"
    except Exception as exc:
        state["error"] = str(exc)
    return state
