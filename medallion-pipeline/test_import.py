import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from agents.orchestrator import (
        run_until_bronze_sttm,
        run_bronze_to_silver_sttm,
        run_silver_to_gold_sttm,
        run_gold_and_report,
    )
except Exception as exc:
    print(f"❌ IMPORT ERROR: {exc}")
    traceback.print_exc()
else:
    print("✅ SUCCESS! All imports worked.")
