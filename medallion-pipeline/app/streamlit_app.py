"""Human-facing Streamlit entry point for the IDAMP pipeline."""

import sys
import json
import html
from pathlib import Path
from textwrap import dedent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from core.audit import AuditLogger
from core.config import LANDING_DIR, STTM_DIR
from agents.orchestrator import (
    run_until_bronze_sttm,
    run_bronze_to_silver_sttm,
    run_silver_to_gold_sttm,
    run_gold_and_report,
)

st.set_page_config(
    page_title="IDAMP - Intent-Driven Agentic Medallion Pipeline",
    page_icon="🏗️",
    layout="wide",
)

PROGRESS_STEPS = [
    ("upload", "Upload & Intent"),
    ("bronze_sttm", "Bronze STTM Review"),
    ("bronze_load", "Bronze Layer Load"),
    ("silver_sttm", "Silver STTM Review"),
    ("silver_load", "Silver Layer Load"),
    ("gold_sttm", "Gold STTM Review"),
    ("gold_load", "Gold Layer Load"),
    ("report", "Executive Report"),
]

SELECTION_COL = "_selected_for_approval"


def render_progress_banner(current_phase: str, pipeline_state: dict | None = None, report_complete: bool = False):
    """Render a simple progress banner for the workflow phases."""
    steps = [phase for phase, _ in PROGRESS_STEPS]
    current_index = steps.index(current_phase) if current_phase in steps else 0

    st.markdown("### Workflow Progress")
    cols = st.columns(len(PROGRESS_STEPS))
    for index, (phase, label) in enumerate(PROGRESS_STEPS):
        with cols[index]:
            if index < current_index:
                st.success(f"✅ {label}")
            elif index == current_index:
                st.info(f"🔵 {label}")
            else:
                st.caption(f"○ {label}")

    if report_complete:
        st.success("Report completed successfully.")
    elif pipeline_state:
        st.caption(f"Current run: {pipeline_state.get('run_id', 'unknown')}")


def _reset_analysis_session():
    st.session_state.phase = "upload"
    st.session_state.pipeline_state = {}
    st.session_state.current_run_id = ""


def _prepare_sttm_editor_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[SELECTION_COL] = True
    for column in df.columns:
        if column != SELECTION_COL:
            df[column] = df[column].astype(str)
    return df


def _extract_selected_rows(edited_df: pd.DataFrame) -> pd.DataFrame:
    if SELECTION_COL not in edited_df.columns:
        return edited_df
    selected_df = edited_df[edited_df[SELECTION_COL] == True].copy()
    return selected_df.drop(columns=[SELECTION_COL])


def _current_audit_logs() -> list[dict]:
    run_id = st.session_state.get("current_run_id", "")
    if not run_id:
        return []
    try:
        return AuditLogger(run_id).get_logs()
    except Exception:
        return []


def _format_audit_entry(entry: dict) -> str:
    timestamp = entry.get("timestamp", "unknown")
    agent = entry.get("agent", "unknown")
    action = entry.get("action", "unknown")
    rationale = entry.get("rationale", "")
    phase = entry.get("phase", "")
    status = entry.get("status", "")
    return f"[{timestamp}] {agent} · {action} · phase={phase} · status={status}\n{rationale}"


def _status_class(entry: dict) -> str:
    status = str(entry.get("status", "")).lower()
    if "fail" in status or status == "failed":
        return "is-failed"
    if "success" in status or status == "completed":
        return "is-success"
    if "progress" in status or status in {"running", "started", "in_progress"}:
        return "is-progress"
    return "is-neutral"


def _render_audit_card(entry: dict, latest: bool = False) -> str:
    status_class = _status_class(entry)
    timestamp = entry.get("timestamp", "unknown")
    agent = entry.get("agent", "unknown")
    action = entry.get("action", "unknown")
    rationale = entry.get("rationale", "No rationale provided.")
    phase = entry.get("phase", "unknown")
    status = entry.get("status", "unknown")

    card_html = dedent(
        f"""
        <div class="audit-card {'latest' if latest else ''} {status_class}">
          <div class="audit-card__header">
            <span class="audit-card__agent">{html.escape(agent)}</span>
            <span class="audit-card__status">{html.escape(status)}</span>
          </div>
          <div class="audit-card__meta">{html.escape(timestamp)} · {html.escape(phase)}</div>
          <div class="audit-card__action">{html.escape(action)}</div>
          <div class="audit-card__rationale">{html.escape(rationale)}</div>
        </div>
        """
    )
    return card_html


def render_audit_trail_panel():
    logs = _current_audit_logs()
    if not logs:
        st.info("No audit logs available yet.")
        return

    latest_entry = logs[-1]
    previous_entries = logs[:-1][::-1]

    css = dedent(
        """
        <style>
        .audit-panel { display: grid; gap: 16px; }
        .audit-panel__header { display: flex; justify-content: space-between; align-items: center; }
        .audit-card { background: #ffffff; border-radius: 18px; padding: 18px; box-shadow: 0 14px 40px rgba(15, 23, 42, 0.06); }
        .audit-card.latest { border: 1px solid #2563eb; }
        .audit-card.is-success { border-left: 6px solid #22c55e; }
        .audit-card.is-failed { border-left: 6px solid #ef4444; }
        .audit-card.is-progress { border-left: 6px solid #f59e0b; }
        .audit-card.is-neutral { border-left: 6px solid #64748b; }
        .audit-card__header { display: flex; justify-content: space-between; gap: 12px; font-weight: 700; }
        .audit-card__meta { color: #64748b; margin-top: 6px; }
        .audit-card__action { margin-top: 12px; font-size: 1rem; font-weight: 600; }
        .audit-card__rationale { margin-top: 10px; color: #334155; white-space: pre-wrap; }
        .audit-list { max-height: 360px; overflow-y: auto; display: grid; gap: 12px; margin-top: 14px; }
        .audit-download { margin-top: 10px; }
        </style>
        """
    )

    st.markdown(css, unsafe_allow_html=True)
    st.markdown("<div class='audit-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='audit-panel__header'><h3>Audit Trail</h3></div>", unsafe_allow_html=True)

    st.markdown(_render_audit_card(latest_entry, latest=True), unsafe_allow_html=True)

    if previous_entries:
        st.markdown("<div class='audit-list'>", unsafe_allow_html=True)
        for entry in previous_entries:
            st.markdown(_render_audit_card(entry), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    json_data = json.dumps(logs, indent=2)
    st.download_button("Download Audit JSON", json_data, file_name="audit_logs.json", mime="application/json")
    st.markdown("</div>", unsafe_allow_html=True)


def render_app():
    st.title("Intent-Driven Agentic Medallion Workflow")
    st.markdown(
        """
        Build and review a medallion pipeline from raw CSV landing data through bronze, silver, and gold layers.
        Define a business intent and let the agentic pipeline generate structured STTMs, load tables, and produce executive insights.
        """
    )

    st.session_state.setdefault("pipeline_state", None)
    st.session_state.setdefault("phase", "upload")
    st.session_state.setdefault("current_run_id", "")
    st.session_state.setdefault("report_complete", False)

    if st.session_state.pipeline_state and isinstance(st.session_state.pipeline_state, dict):
        st.session_state.current_run_id = st.session_state.pipeline_state.get("run_id", st.session_state.current_run_id)

    render_progress_banner(st.session_state.phase, st.session_state.pipeline_state or {}, st.session_state.report_complete)

    main_col, audit_col = st.columns([3.4, 1.4])

    with audit_col:
        render_audit_trail_panel()

    with main_col:
        if st.session_state.phase == "upload":
            st.header("📤 Phase 1: Upload Data & Define Intent")
            uploaded_files = st.file_uploader(
                "Upload CSV landing datasets",
                type="csv",
                accept_multiple_files=True,
                help="Select one or more CSV files to ingest into the landing layer.",
            )
            business_intent = st.text_area(
                "Business intent or analysis question",
                value="",
                help="Describe the business goal or question that should drive the medallion pipeline.",
                height=140,
            )

            submit_disabled = not uploaded_files or not business_intent.strip()
            start_button = st.button("🚀 Start Workflow", disabled=submit_disabled)

            if start_button:
                LANDING_DIR.mkdir(parents=True, exist_ok=True)
                saved_paths = []
                for uploaded_file in uploaded_files:
                    target_path = LANDING_DIR / uploaded_file.name
                    with open(target_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    saved_paths.append(str(target_path))

                with st.spinner("🔍 Profiling data..."):
                    pipeline_state = run_until_bronze_sttm(saved_paths, business_intent)

                st.session_state.pipeline_state = pipeline_state
                if isinstance(pipeline_state, dict):
                    st.session_state.current_run_id = pipeline_state.get("run_id", st.session_state.current_run_id)
                elif hasattr(pipeline_state, "run_id"):
                    st.session_state.current_run_id = getattr(pipeline_state, "run_id", st.session_state.current_run_id)

                st.session_state.phase = "bronze_sttm"
                st.rerun()

        elif st.session_state.phase == "bronze_sttm":
            st.header("🥉 Phase 2: Review Bronze Layer STTM")
            st.info(
                "The Bronze layer captures raw landing data ingestion and basic schema extraction. "
                "Review the generated STTM rules before the pipeline continues to the Silver layer."
            )

            state = st.session_state.pipeline_state or {}
            bronzew_path = state.get("sttm_bronze_path")
            if not bronzew_path:
                st.error("Unable to load Bronze STTM metadata path.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            try:
                sttm_df = pd.read_csv(bronzew_path)
            except Exception as exc:
                st.error(f"Failed to load Bronze STTM CSV: {exc}")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            if sttm_df.empty:
                st.error("Bronze STTM file is empty. Restarting the workflow is required.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            editor_df = _prepare_sttm_editor_df(sttm_df)
            st.write(f"Total Bronze STTM rules generated: {len(editor_df)}")
            edited_df = st.data_editor(editor_df, num_rows="dynamic", use_container_width=True)

            if st.button("✅ Approve & Continue"):
                approved_df = _extract_selected_rows(edited_df)
                try:
                    approved_df.to_csv(bronzew_path, index=False)
                    with st.spinner("🔧 Applying Bronze approval and generating Silver STTM..."):
                        updated_state = run_bronze_to_silver_sttm(state)
                    st.session_state.pipeline_state = updated_state
                    st.session_state.phase = "silver_sttm"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to approve Bronze STTM: {exc}")

        elif st.session_state.phase == "silver_sttm":
            st.header("🥈 Phase 3: Review Silver Layer STTM")
            st.info(
                "The Silver layer normalizes and cleanses data for downstream analytics. "
                "Review the Silver STTM before promoting the model to the Gold layer."
            )

            state = st.session_state.pipeline_state or {}
            silver_path = state.get("sttm_silver_path")
            if not silver_path:
                st.error("Unable to load Silver STTM metadata path.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            try:
                sttm_df = pd.read_csv(silver_path)
            except Exception as exc:
                st.error(f"Failed to load Silver STTM CSV: {exc}")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            if sttm_df.empty:
                st.error("Silver STTM file is empty. Restarting the workflow is required.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            editor_df = _prepare_sttm_editor_df(sttm_df)
            st.write(f"Total Silver STTM rules generated: {len(editor_df)}")
            edited_df = st.data_editor(editor_df, num_rows="dynamic", use_container_width=True)

            if st.button("✅ Approve & Continue"):
                approved_df = _extract_selected_rows(edited_df)
                try:
                    approved_df.to_csv(silver_path, index=False)
                    with st.spinner("🔧 Applying Silver approval and generating Gold STTM..."):
                        updated_state = run_silver_to_gold_sttm(state)
                    st.session_state.pipeline_state = updated_state
                    st.session_state.phase = "gold_sttm"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to approve Silver STTM: {exc}")

        elif st.session_state.phase == "gold_sttm":
            st.header("🥇 Phase 4: Review Gold Layer STTM")
            st.info(
                "The Gold layer prepares analytics-ready tables and metrics for executive reporting. "
                "Review the final STTM before running the report generation stage."
            )

            state = st.session_state.pipeline_state or {}
            gold_path = state.get("sttm_gold_path")
            if not gold_path:
                st.error("Unable to load Gold STTM metadata path.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            try:
                sttm_df = pd.read_csv(gold_path)
            except Exception as exc:
                st.error(f"Failed to load Gold STTM CSV: {exc}")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            if sttm_df.empty:
                st.error("Gold STTM file is empty. Restarting the workflow is required.")
                if st.button("Restart workflow"):
                    _reset_analysis_session()
                    st.rerun()
                return

            editor_df = _prepare_sttm_editor_df(sttm_df)
            st.write(f"Total Gold STTM rules generated: {len(editor_df)}")
            edited_df = st.data_editor(editor_df, num_rows="dynamic", use_container_width=True)

            if st.button("✅ Approve & Execute"):
                approved_df = _extract_selected_rows(edited_df)
                try:
                    approved_df.to_csv(gold_path, index=False)
                    with st.spinner("🚀 Executing Gold STTM and building the report..."):
                        updated_state = run_gold_and_report(state)
                    st.session_state.pipeline_state = updated_state
                    st.session_state.phase = "report"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to approve Gold STTM: {exc}")

        elif st.session_state.phase == "report":
            st.header("📊 Phase 5: Executive Report")
            st.session_state.report_complete = True

            state = st.session_state.pipeline_state or {}
            report_path = state.get("report_path")
            if report_path and Path(report_path).exists():
                try:
                    report_html = Path(report_path).read_text(encoding="utf-8")
                    # st.components.v1.html(report_html, height=2000, scrolling=True)
                    st.iframe(report_html, height=2000)

                    download_col, reset_col = st.columns([1.2, 0.8])
                    with download_col:
                        with open(report_path, "rb") as f:
                            report_bytes = f.read()
                        st.download_button(
                            "📥 Download Report",
                            report_bytes,
                            file_name=Path(report_path).name,
                            mime="text/html",
                        )
                    with reset_col:
                        if st.button("🔄 Start New Analysis"):
                            _reset_analysis_session()
                            st.rerun()
                except Exception as exc:
                    st.error(f"Failed to display report: {exc}")
            else:
                st.error("Report file not found. Please check the pipeline execution.")


if __name__ == "__main__":
    render_app()
