from pathlib import Path

# Project Root
ROOT_DIR = Path(__file__).resolve().parents[2]

# Config File
CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"

# Data Folder
DATA_DIR = ROOT_DIR / "data"

# Models Folder
MODELS_DIR = ROOT_DIR / "models"

# Reports Folder
REPORTS_DIR = ROOT_DIR / "reports"

# Logs Folder
LOGS_DIR = ROOT_DIR / "logs"