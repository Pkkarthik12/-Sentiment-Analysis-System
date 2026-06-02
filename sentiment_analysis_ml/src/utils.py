"""
Utility functions for sentiment analysis project.
"""

import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
from config.config import LOG_DIR, LOG_FORMAT, LOG_LEVEL


def setup_logger(name: str, log_file: str = None) -> logging.Logger:
    """
    Setup a logger with console and file handlers.
    
    Args:
        name: Logger name
        log_file: Optional log file path
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    formatter = logging.Formatter(LOG_FORMAT)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = LOG_DIR / log_file
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_model_config(config: Dict[str, Any], filepath: Path) -> None:
    """
    Save model configuration to JSON file.
    
    Args:
        config: Configuration dictionary
        filepath: Path to save config
    """
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=4)


def load_model_config(filepath: Path) -> Dict[str, Any]:
    """
    Load model configuration from JSON file.
    
    Args:
        filepath: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def print_metrics(metrics: Dict[str, float], model_name: str = "") -> None:
    """
    Pretty print model metrics.
    
    Args:
        metrics: Dictionary of metrics
        model_name: Name of the model
    """
    print("\n" + "="*50)
    if model_name:
        print(f"Model: {model_name}")
    print("="*50)
    
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric.upper():.<30} {value:.4f}")
        else:
            print(f"{metric.upper():.<30} {value}")
    
    print("="*50 + "\n")


def create_confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """
    Create confusion matrix as dictionary for easy interpretation.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Confusion matrix dictionary
    """
    cm = {
        'TP': np.sum((y_true == 1) & (y_pred == 1)),
        'TN': np.sum((y_true == 0) & (y_pred == 0)),
        'FP': np.sum((y_true == 0) & (y_pred == 1)),
        'FN': np.sum((y_true == 1) & (y_pred == 0))
    }
    return cm


def calculate_additional_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate additional evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    cm = create_confusion_matrix_dict(y_true, y_pred)
    
    sensitivity = cm['TP'] / (cm['TP'] + cm['FN']) if (cm['TP'] + cm['FN']) > 0 else 0
    specificity = cm['TN'] / (cm['TN'] + cm['FP']) if (cm['TN'] + cm['FP']) > 0 else 0
    
    return {
        'sensitivity': sensitivity,
        'specificity': specificity,
        'tp': int(cm['TP']),
        'tn': int(cm['TN']),
        'fp': int(cm['FP']),
        'fn': int(cm['FN'])
    }


def validate_input(text: str, min_length: int = 1, max_length: int = 10000) -> Tuple[bool, str]:
    """
    Validate input text for prediction.
    
    Args:
        text: Input text
        min_length: Minimum text length
        max_length: Maximum text length
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(text, str):
        return False, "Input must be a string"
    
    if len(text) < min_length:
        return False, f"Text must be at least {min_length} characters"
    
    if len(text) > max_length:
        return False, f"Text must be at most {max_length} characters"
    
    if text.strip() == "":
        return False, "Text cannot be empty or whitespace"
    
    return True, ""


def ensure_path_exists(path: Path) -> Path:
    """
    Ensure directory path exists, create if necessary.
    
    Args:
        path: Path to ensure
        
    Returns:
        The path
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_text_for_display(text: str, max_length: int = 100) -> str:
    """
    Clean and truncate text for display.
    
    Args:
        text: Text to clean
        max_length: Maximum display length
        
    Returns:
        Cleaned text
    """
    text = text.strip()
    if len(text) > max_length:
        text = text[:max_length] + "..."
    return text


logger = setup_logger(__name__)
