"""
Utility Module for Emotion Detection & Personalized Learning Support Engine.

Contains reusable helper functions for text cleaning, file IO, and folder operations.
"""

import re
import string
from pathlib import Path
from typing import Union, List, Optional
import pandas as pd
from app.logger import get_logger

logger = get_logger(__name__)

def clean_text(text: str, lower: bool = True, remove_special: bool = False) -> str:
    """
    Cleans a text string by removing extra whitespace, normalising punctuation,
    and optionally converting to lowercase and stripping special characters.

    Args:
        text (str): Input raw text.
        lower (bool): If True, converts text to lowercase.
        remove_special (bool): If True, strips non-alphanumeric characters (except whitespace).

    Returns:
        str: Cleaned text.
    """
    if not isinstance(text, str):
        logger.warning(f"Expected string input to clean_text, received: {type(text)}")
        return ""
    
    # Strip leading/trailing whitespaces
    text = text.strip()
    
    # Replace multiple whitespaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    
    if lower:
        text = text.lower()
        
    if remove_special:
        # Keep alphanumeric, spaces, and basic punctuation (? ! .)
        text = re.sub(r"[^a-zA-Z0-9\s\.\?\!]", "", text)
        
    return text

def read_csv(filepath: Union[str, Path]) -> pd.DataFrame:
    """
    Safely reads a CSV file into a Pandas DataFrame.

    Args:
        filepath (Union[str, Path]): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded DataFrame (empty on failure).
    """
    path = Path(filepath)
    if not path.exists():
        logger.error(f"CSV file not found at path: {path}")
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(path)
        logger.info(f"Successfully loaded CSV file from {path} with {len(df)} rows.")
        return df
    except Exception as e:
        logger.error(f"Failed to read CSV at {path}: {str(e)}", exc_info=True)
        return pd.DataFrame()

def write_csv(df: pd.DataFrame, filepath: Union[str, Path]) -> bool:
    """
    Safely writes a Pandas DataFrame to a CSV file.

    Args:
        df (pd.DataFrame): DataFrame to save.
        filepath (Union[str, Path]): Target output file path.

    Returns:
        bool: True if writing succeeded, False otherwise.
    """
    path = Path(filepath)
    try:
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Successfully wrote CSV file to {path} with {len(df)} rows.")
        return True
    except Exception as e:
        logger.error(f"Failed to write CSV to {path}: {str(e)}", exc_info=True)
        return False

def create_directory(dir_path: Union[str, Path]) -> None:
    """
    Helper utility to ensure a directory exists.

    Args:
        dir_path (Union[str, Path]): Path of directory to create.
    """
    path = Path(dir_path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {path}")

def future_preprocess_tokens(text: str) -> List[str]:
    """
    Placeholder utility for NLP tokenization, stopword removal, etc.
    Ready to be filled in during Phase 2 training.

    Args:
        text (str): Pre-cleaned study problem text.

    Returns:
        List[str]: List of token strings.
    """
    words = text.split()
    cleaned_words = [w.strip(string.punctuation) for w in words]
    return [w for w in cleaned_words if w]

def log_interaction(
    student_input: str,
    predicted_emotion: str,
    confidence: float,
    selected_model: str,
    gemini_response: str
) -> bool:
    """
    Appends a single interaction record to data/logs/history.csv.
    Creates headers if the file is newly generated.

    Args:
        student_input (str): Original query from the student.
        predicted_emotion (str): Classified emotion label.
        confidence (float): Probability score.
        selected_model (str): Active model identifier.
        gemini_response (str): Markdown response text.

    Returns:
        bool: True if logged successfully, False otherwise.
    """
    from datetime import datetime
    import csv
    from app.config import LOGS_DIR
    
    csv_path = LOGS_DIR / "history.csv"
    headers = ["Timestamp", "Student Input", "Predicted Emotion", "Confidence", "Selected Model", "Gemini Response"]
    
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    
    try:
        with open(csv_path, mode="a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(headers)
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([
                timestamp,
                student_input,
                predicted_emotion,
                round(confidence, 4),
                selected_model,
                gemini_response
            ])
            logger.info(f"Interaction logged successfully to {csv_path}")
            return True
    except Exception as e:
        logger.error(f"Failed to log interaction to {csv_path}: {e}", exc_info=True)
        return False
