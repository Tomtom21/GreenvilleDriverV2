from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
DATASETS_DIR = ROOT / "data" / "datasets"
SESSIONS_DIR = ROOT / "data" / "sessions"
RAW_VIDEOS_DIR = ROOT / "data" / "raw_videos"
TEST_SESSION = SESSIONS_DIR / "drive05"
OUTPUTS_DIR = ROOT / "outputs"
