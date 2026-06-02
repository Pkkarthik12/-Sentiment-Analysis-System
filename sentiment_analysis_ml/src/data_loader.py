"""
Data loading and processing utilities for sentiment analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
from config.config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, TEST_SIZE, 
    VALIDATION_SIZE, RANDOM_STATE
)
from src.utils import setup_logger

logger = setup_logger(__name__, 'data_loading.log')


class DataLoader:
    """Load and preprocess sentiment analysis data."""
    
    def __init__(self, data_path: str, label_column: str = 'label', text_column: str = 'text'):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to CSV file
            label_column: Name of label column
            text_column: Name of text column
        """
        self.data_path = Path(data_path)
        self.label_column = label_column
        self.text_column = text_column
        self.df = None
        self.logger = logger
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Returns:
            DataFrame with data
        """
        try:
            self.df = pd.read_csv(self.data_path)
            self.logger.info(f"Loaded data from {self.data_path}: {len(self.df)} samples")
            return self.df
        except FileNotFoundError:
            self.logger.error(f"File not found: {self.data_path}")
            raise
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
    
    def validate_data(self) -> bool:
        """
        Validate data integrity.
        
        Returns:
            True if valid, False otherwise
        """
        if self.df is None:
            self.logger.error("No data loaded")
            return False
        
        # Check required columns
        if self.text_column not in self.df.columns:
            self.logger.error(f"Column '{self.text_column}' not found")
            return False
        
        if self.label_column not in self.df.columns:
            self.logger.error(f"Column '{self.label_column}' not found")
            return False
        
        # Check for null values
        nulls = self.df[[self.text_column, self.label_column]].isnull().sum()
        if nulls.any():
            self.logger.warning(f"Found null values: {nulls}")
            self.df = self.df.dropna(subset=[self.text_column, self.label_column])
        
        self.logger.info("Data validation passed")
        return True
    
    def get_label_distribution(self) -> dict:
        """
        Get distribution of labels.
        
        Returns:
            Dictionary with label counts
        """
        if self.df is None:
            self.logger.error("No data loaded")
            return {}
        
        distribution = self.df[self.label_column].value_counts().to_dict()
        self.logger.info(f"Label distribution: {distribution}")
        return distribution
    
    def load_and_split(self, 
                       test_size: float = TEST_SIZE,
                       validation_size: float = VALIDATION_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load data and split into train/test sets.
        
        Args:
            test_size: Proportion for test set
            validation_size: Proportion for validation set (from training data)
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.load_data()
        
        if not self.validate_data():
            raise ValueError("Data validation failed")
        
        X = self.df[self.text_column].values
        y = self.df[self.label_column].values
        
        # Convert labels to numeric if needed
        if not np.issubdtype(y.dtype, np.integer):
            unique_labels = np.unique(y)
            label_map = {label: idx for idx, label in enumerate(unique_labels)}
            y = np.array([label_map[label] for label in y])
            self.logger.info(f"Converted labels: {label_map}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=RANDOM_STATE,
            stratify=y
        )
        
        self.logger.info(f"Data split - Train: {len(X_train)}, Test: {len(X_test)}")
        self.logger.info(f"Train label distribution: {np.bincount(y_train.astype(int))}")
        
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, X: np.ndarray, y: np.ndarray, filename: str) -> None:
        """
        Save processed data to CSV.
        
        Args:
            X: Feature data
            y: Labels
            filename: Output filename
        """
        df = pd.DataFrame({
            self.text_column: X,
            self.label_column: y
        })
        
        filepath = PROCESSED_DATA_DIR / filename
        df.to_csv(filepath, index=False)
        self.logger.info(f"Saved processed data to {filepath}")
    
    def get_sample(self, n_samples: int = 5) -> pd.DataFrame:
        """
        Get random samples from data.
        
        Args:
            n_samples: Number of samples to return
            
        Returns:
            DataFrame with samples
        """
        if self.df is None:
            self.logger.error("No data loaded")
            return pd.DataFrame()
        
        return self.df.sample(n=min(n_samples, len(self.df)))
    
    def get_statistics(self) -> dict:
        """
        Get data statistics.
        
        Returns:
            Dictionary with statistics
        """
        if self.df is None:
            return {}
        
        text_lengths = self.df[self.text_column].str.len()
        
        stats = {
            'total_samples': len(self.df),
            'avg_text_length': float(text_lengths.mean()),
            'min_text_length': int(text_lengths.min()),
            'max_text_length': int(text_lengths.max()),
            'unique_labels': int(self.df[self.label_column].nunique()),
            'missing_values': int(self.df[[self.text_column, self.label_column]].isnull().sum().sum())
        }
        
        return stats


def create_sample_data(output_path: str = None) -> pd.DataFrame:
    """
    Create sample sentiment data for testing.
    
    Args:
        output_path: Optional path to save sample data
        
    Returns:
        Sample DataFrame
    """
    sample_data = {
        'text': [
            'This movie was absolutely amazing! Best film I have seen.',
            'Terrible experience, waste of time and money.',
            'It was okay, nothing special but watchable.',
            'Outstanding performance by all actors!',
            'Horrible dialogue and poor cinematography.',
            'Average movie, some good parts and some bad.',
            'I loved every minute of it!',
            'Worst movie ever made, completely disappointing.',
            'Pretty good, would recommend to friends.',
            'Not bad, but could have been better.',
        ],
        'label': [2, 0, 1, 2, 0, 1, 2, 0, 2, 1]  # 0: negative, 1: neutral, 2: positive
    }
    
    df = pd.DataFrame(sample_data)
    
    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Sample data saved to {output_path}")
    
    return df
