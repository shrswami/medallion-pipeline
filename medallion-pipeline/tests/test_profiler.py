import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd

from agents.profiler import profile_dataset, profile_multiple_datasets


class TestProfiler:
    def test_profile_dataset_creates_json(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.profiler.PROFILES_DIR", tmp_path)

        csv_path = tmp_path / "sales.csv"
        pd.DataFrame(
            {
                "transaction_id": [1, 2],
                "amount": [100.0, 200.0],
                "store_id": [10, None],
            }
        ).to_csv(csv_path, index=False)

        monkeypatch.setattr(
            "agents.profiler._create_profiler_agent",
            lambda file_paths, run_id: object(),
        )

        profile_path = profile_dataset(str(csv_path), "run-1", "Profile sales data")

        assert Path(profile_path).exists()
        with Path(profile_path).open("r", encoding="utf-8") as file:
            profile = json.load(file)

        assert profile["run_id"] == "run-1"
        assert profile["task_description"] == "Profile sales data"
        assert profile["file_inspection"][str(csv_path)]["shape"] == [2, 3]
        assert profile["statistics"][str(csv_path)]["row_count"] == 2
        assert "amount" in profile["statistics"][str(csv_path)]["columns"]

    def test_profile_multiple_datasets(self, tmp_path, monkeypatch):
        monkeypatch.setattr("agents.profiler.PROFILES_DIR", tmp_path)

        csv_one = tmp_path / "sales.csv"
        csv_two = tmp_path / "products.csv"
        pd.DataFrame({"transaction_id": [1, 2], "amount": [100.0, 200.0]}).to_csv(csv_one, index=False)
        pd.DataFrame({"product_id": [1, 2], "category": ["A", "B"]}).to_csv(csv_two, index=False)

        monkeypatch.setattr(
            "agents.profiler._create_profiler_agent",
            lambda file_paths, run_id: object(),
        )

        profile_path = profile_multiple_datasets([str(csv_one), str(csv_two)], "run-2", "Profile multi-dataset")

        assert Path(profile_path).exists()
        with Path(profile_path).open("r", encoding="utf-8") as file:
            profile = json.load(file)

        assert len(profile["semantic_meanings"]) == 2
        assert str(csv_one) in profile["statistics"]
        assert str(csv_two) in profile["statistics"]
        assert profile["task_description"] == "Profile multi-dataset"
