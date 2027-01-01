"""Every setting the project has, in one place.

Inputs: environment variables (from .env). Outputs: paths, model names, idle and exam settings.
Two numbers decide how the whole system behaves: how long "quiet" is (IDLE_SECONDS)
and how good a local model must be before it gets a job (PASS_MARK).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# --- Paths -------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("NIGHT_SCHOOL_DATA", ROOT / "data"))
DB_PATH = DATA_DIR / "night_school.db"
TRAIN_PATH = Path(os.environ.get("NIGHT_SCHOOL_TRAIN", ROOT / "train.jsonl"))
MODELS_DIR = Path(os.environ.get("NIGHT_SCHOOL_MODELS", ROOT / "models"))
REPORT_PATH = DATA_DIR / "report.png"

# --- Models ------------------------------------------------------------------
BIG_MODEL = "gemini-3.5-flash-lite"   # the teacher; owns every job at the start
SMALL_MODEL = os.environ.get("SMALL_MODEL", "qwen3.5:2b")   # the untrained student, served by Ollama
TRAINED_PREFIX = "night-school-"      # models/round1.gguf -> night-school-round1

# --- The two numbers that matter ----------------------------------------------
IDLE_SECONDS = _float("IDLE_SECONDS", 60)   # no request for this long = desk is quiet
PASS_MARK = _float("PASS_MARK", 0.9)        # exam score needed to take a job

# --- Traffic and exams --------------------------------------------------------
WEEK_SIZE = 160          # messages per simulated week (40 per job)
HELD_OUT_EVERY = 3       # every 3rd good Gemini answer per job is kept for exams, never trained on
MIN_EXAM_SIZE = 10       # a job is not examined until it has this many held-out answers
WATCH_POLL_SECONDS = 5   # how often the watcher checks whether the desk is quiet

# --- Spot checks on jobs the local model owns ------------------------------------
SPOT_CHECK_EVERY = 4     # every 4th local answer per job is also asked of the teacher
MIN_SPOT_CHECKS = 10     # a job is judged on spot checks only once it has this many

# --- Gemini free tier ---------------------------------------------------------
GEMINI_RPM = _float("GEMINI_RPM", 10)   # requests per minute; lower it if you see 429s
GEMINI_MAX_RETRIES = 6


def gemini_api_key() -> str:
    """Return the Gemini key, or stop with a message that names what is missing."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and paste your free key "
            "from https://aistudio.google.com/apikey"
        )
    return key
