"""
Configuration Module for Emotion Detection & Personalized Learning Support Engine.

This module loads environment variables, defines absolute project paths, 
and ensures required directories are created automatically at startup.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Define directory roots relative to this file
# Emotion-Learning-Support/app/config.py -> Emotion-Learning-Support/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env in project root
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Read Environment Variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Directory Paths
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "dataset"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR = DATA_DIR / "logs"

MODELS_DIR = PROJECT_ROOT / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Log configuration
LOG_FILE_PATH = LOGS_DIR / "app.log"

def create_required_directories() -> None:
    """
    Creates project folders automatically if they are missing.
    Ensures safe initialization on first setup.
    """
    directories = [
        DATA_DIR,
        DATASET_DIR,
        PROCESSED_DIR,
        LOGS_DIR,
        MODELS_DIR,
        SAVED_MODELS_DIR,
        NOTEBOOKS_DIR,
        ASSETS_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        # Create empty .gitkeep files to maintain directory structures in Git
        gitkeep = directory / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()

# Run directory creation on import to ensure folders are present before logging/utils execute
create_required_directories()

def get_config_summary() -> dict:
    """
    Returns a dictionary of current configuration parameters.
    
    Returns:
        dict: Configuration variables.
    """
    return {
        "PROJECT_ROOT": str(PROJECT_ROOT),
        "GEMINI_API_KEY_CONFIGURED": bool(GEMINI_API_KEY),
        "DATA_DIR": str(DATA_DIR),
        "MODELS_DIR": str(MODELS_DIR),
        "LOG_FILE_PATH": str(LOG_FILE_PATH),
    }
