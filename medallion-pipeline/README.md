# 🏅 Agentic Medallion Pipeline

A guided, agentic data engineering workflow that turns uploaded CSV files and a business question into a bronze, silver, gold, and reporting pipeline with approval checkpoints.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Agents](#agents)
- [Setup & Installation](#setup--installation)
- [Running the Pipeline](#running-the-pipeline)
- [Configuration](#configuration)
- [FAQ](#faq)

## Overview

Traditional data engineering often requires hand-built pipelines, manual schema mapping, and repeated back-and-forth between analysts and engineers. This project replaces that friction with an intent-driven workflow.

With this tool, you can:
- upload CSV files to the landing layer
- describe the business question or intent
- review STTM rules at each layer
- approve the next phase when ready
- receive a polished executive report

The agents automate the heavy lifting:
- profiling datasets
- generating STTM rules
- executing bronze, silver, and gold transformations
- producing reporting artifacts

## Architecture

```text
Streamlit UI
   ↓
Orchestrator Supervisor
   ↓
Specialist Agents
   ↓
Storage & Outputs
   ├─ Landing data
   ├─ STTM CSVs
   ├─ Bronze / Silver / Gold Parquet
   └─ HTML reports
```

| Phase | Agent(s) | Output | Gate |
|---|---|---|---|
| 1 | Profiler + STTM Generator | Profile JSON + Bronze STTM | Intent + upload |
| 2 | Bronze Agent | Bronze Parquet + Silver STTM | Bronze STTM approval |
| 3 | Silver Agent | Silver Parquet + Gold STTM | Silver STTM approval |
| 4 | Gold Agent + Reporter | Gold Parquet + HTML report | Gold STTM approval |

## How It Works

### Medallion flow

```text
Raw data → Bronze → Silver → Gold → Report
```

| Layer | Purpose | Typical Output |
|---|---|---|
| Raw / Landing | Source files uploaded by the user | CSV files |
| Bronze | Raw ingestion and metadata capture | Parquet tables |
| Silver | Cleansing, normalization, and quality rules | Cleaned Parquet tables |
| Gold | Analytics-ready tables and metrics | Business-ready Parquet tables |
| Report | Narrative and visual insight | HTML report |

### Agentic pattern

The workflow follows this pattern:

```text
THINK → INSPECT → PLAN → ACT → VERIFY
```

Each agent inspects available data, prepares a plan, performs transformations, and validates results before handing off to the next phase.

## Project Structure

```text
medallion-pipeline/
├── agents/                  # Specialist agents for profiling, STTM generation, bronze/silver/gold, reporting
├── app/                     # Streamlit application entry point
├── core/                    # Configuration, audit logging, observability, and state helpers
├── data/                    # Sample landing data and fixtures
├── reports/                 # Generated HTML reports
├── tests/                   # Unit tests for agent and workflow behavior
├── .env.example             # Sample environment configuration
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## Agents

- Profiler Agent: inspects uploaded datasets and generates a combined data profile JSON.
- STTM Generator: produces Bronze, Silver, and Gold STTM rule files for transformation guidance.
- Bronze Agent: ingests landing data into bronze Parquet tables.
- Silver Agent: applies cleaning and normalization to bronze outputs.
- Gold Agent: builds analytics-ready gold tables from silver outputs.
- Reporter Agent: runs DuckDB queries and builds an HTML report.
- Orchestrator: coordinates the phase-by-phase workflow and approvals.

## Setup & Installation

### Prerequisites

- Python 3.10+
- A virtual environment tool such as `venv`
- API credentials for your chosen LLM provider

### Clone and install

```bash
git clone <repo-url>
cd medallion-pipeline
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure environment

Copy the sample environment file and fill in your keys:

```bash
cp .env.example .env
```

Then edit `.env` with your provider settings such as:
- `LLM_PROVIDER`
- `OPENAI_API_KEY`
- `GROQ_API_KEY`
- `GOOGLE_API_KEY`
- `GITHUB_TOKEN`

## Running the Pipeline

Start the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Then:
1. upload CSV files
2. describe your business intent
3. review each STTM layer
4. approve the workflow to continue
5. review the generated HTML report

## Configuration

The application reads settings from `.env` and uses shared configuration helpers in the `core` package.

Key options include:
- provider selection
- model names
- storage directories for profiles, STTM files, reports, and audit logs

## FAQ

### What is the medallion architecture?
It is a layered approach to data modeling where data moves from raw ingestion to curated analytics-ready outputs.

### Can I skip approval steps?
The workflow is designed to pause for review at each major STTM layer so users can validate transformations before continuing.

### Does this require an LLM?
Yes, the agentic workflow uses an LLM-backed agent layer for profiling, STTM generation, and orchestration. You can configure any supported provider in `.env`.

### Where are outputs stored?
Outputs are written to directories such as `data/`, `reports/`, and the relevant agent-specific output folders managed by the config layer.
