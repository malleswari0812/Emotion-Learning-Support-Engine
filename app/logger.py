"""
Logging Module for Emotion Detection & Personalized Learning Support Engine.

Sets up professional logging to stdout and app.log.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from app.config import LOG_FILE_PATH

# Log message format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

def get_logger(name: str = "app") -> logging.Logger:
    """
    Returns a configured logger with the given name.
    It logs both to terminal and to the file logs/app.log.
    
    Args:
        name (str): Name of the logger, typically __name__.
        
    Returns:
        logging.Logger: Configured logger object.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if logger is already configured
    if not logger.handlers:
        # Create formatter
        formatter = logging.Formatter(LOG_FORMAT)

        # File Handler (Rotating file to prevent disk fill-up)
        file_handler = RotatingFileHandler(
            LOG_FILE_PATH, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
