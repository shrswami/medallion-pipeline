import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
LANDING_DIR = DATA_DIR / "landing"
PROFILES_DIR = DATA_DIR / "profiles"
STTM_DIR = DATA_DIR / "sttm"
BRONZE_DIR = DATA_DIR / "bronze_layer"
SILVER_DIR = DATA_DIR / "silver_layer"
GOLD_DIR = DATA_DIR / "gold_layer"
REPORTS_DIR = BASE_DIR / "reports"
AUDIT_DIR = BASE_DIR / "audit_logs"
CHROMA_DIR = BASE_DIR / ".chroma"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_MODEL = os.getenv("GITHUB_MODEL", "openai/gpt-4.1-mini")
# GITHUB_BASE_URL = os.getenv("GITHUB_BASE_URL", "https://models.inference.ai.azure.com")
GITHUB_BASE_URL = os.getenv("GITHUB_BASE_URL", "https://models.github.ai/inference")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip()
if LLM_PROVIDER and LLM_PROVIDER.lower() in {"your_groq_api_key_here", "your_google_api_key_here", "your_openai_api_key_here", "github_token", "gpt-4o-mini", "openai/gpt-4.1-mini"}:
    LLM_PROVIDER = ""

if LLM_PROVIDER.lower() == "github":
    if not (GITHUB_TOKEN and GITHUB_TOKEN.lower() not in {"your_github_token_here", "github_token", ""} and GITHUB_TOKEN.startswith("github_pat_")):
        LLM_PROVIDER = ""
if LLM_PROVIDER.lower() == "openai" and not (OPENAI_API_KEY and OPENAI_API_KEY.lower() not in {"your_openai_api_key_here", ""}):
    LLM_PROVIDER = ""
if LLM_PROVIDER.lower() == "groq" and not (GROQ_API_KEY and GROQ_API_KEY.lower() not in {"your_groq_api_key_here", ""}):
    LLM_PROVIDER = ""
if LLM_PROVIDER.lower() == "gemini" and not (GOOGLE_API_KEY and GOOGLE_API_KEY.lower() not in {"your_google_api_key_here", ""}):
    LLM_PROVIDER = ""

if not LLM_PROVIDER:
    if OPENAI_API_KEY and OPENAI_API_KEY.lower() not in {"your_openai_api_key_here", ""}:
        LLM_PROVIDER = "openai"
    elif GROQ_API_KEY and GROQ_API_KEY.lower() not in {"your_groq_api_key_here", ""}:
        LLM_PROVIDER = "groq"
    elif GOOGLE_API_KEY and GOOGLE_API_KEY.lower() not in {"your_google_api_key_here", ""}:
        LLM_PROVIDER = "gemini"
    else:
        LLM_PROVIDER = ""


DIRS_TO_CREATE = [
    DATA_DIR,
    LANDING_DIR,
    PROFILES_DIR,
    STTM_DIR,
    BRONZE_DIR,
    SILVER_DIR,
    GOLD_DIR,
    REPORTS_DIR,
    AUDIT_DIR,
    CHROMA_DIR,
]

for directory in DIRS_TO_CREATE:
    directory.mkdir(parents=True, exist_ok=True)
