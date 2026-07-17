from typing import List, Optional

from pydantic import BaseModel, Field


class PipelineState(BaseModel):
    run_id: str = Field("", description="Unique identifier for the pipeline run")
    status: str = Field("initialized", description="Current status of the pipeline")

    uploaded_files: List[str] = Field(
        default_factory=list,
        description="Paths to uploaded CSV files for ingestion",
    )
    business_intent: str = Field(
        "",
        description="User's business question or intent in plain English",
    )

    profile_path: str = Field(
        "",
        description="Path to the generated data profile JSON file",
    )

    sttm_bronze_path: str = Field(
        "",
        description="Path to the Bronze layer source-to-target mapping rules",
    )
    sttm_silver_path: str = Field(
        "",
        description="Path to the Silver layer source-to-target mapping rules",
    )
    sttm_gold_path: str = Field(
        "",
        description="Path to the Gold layer source-to-target mapping rules",
    )
    hitl_approved: bool = Field(
        False,
        description="Whether the human-in-the-loop has approved the transformation rules",
    )

    bronze_output_paths: List[str] = Field(
        default_factory=list,
        description="List of Bronze layer Parquet output file paths",
    )
    silver_output_paths: List[str] = Field(
        default_factory=list,
        description="List of Silver layer Parquet output file paths",
    )
    gold_output_paths: List[str] = Field(
        default_factory=list,
        description="List of Gold layer Parquet output file paths",
    )

    report_path: str = Field(
        "",
        description="Path to the final generated HTML report",
    )

    error: Optional[str] = Field(
        None,
        description="Optional error message if execution fails",
    )
