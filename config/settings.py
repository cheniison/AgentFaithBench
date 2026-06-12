import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "pi-mono"
PROCESSED_DIR = DATA_DIR / "processed"
TRAJECTORIES_FILE = PROCESSED_DIR / "trajectories.jsonl"
OUTPUT_DIR = DATA_DIR / "output"
INJECTED_DIR = OUTPUT_DIR / "injected"
DETECTION_DIR = OUTPUT_DIR / "detection"

# LLM settings
LLM_API_URL = os.environ.get("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "YOUR_API_KEY_HERE")
LLM_MODEL = "DeepSeek-V3.2"
LLM_TEMPERATURE = 0.3
LLM_TIMEOUT = 600

# Quality gate threshold
QUALITY_THRESHOLD = 7.0

# Context settings
CONTEXT_DOWNSTREAM_MAX_STEPS = 5
