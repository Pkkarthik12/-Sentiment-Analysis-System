"""
Sentiment Analysis ML Package
"""

from src.data_loader import DataLoader, create_sample_data
from src.preprocessor import TextPreprocessor, AdvancedPreprocessor, get_preprocessor
from src.feature_extractor import FeatureExtractor, get_feature_extractor
from src.model import SentimentModel, BaseModel, get_model
from src.predictor import SentimentPredictor, EnsemblePredictor
from src.utils import setup_logger, print_metrics, validate_input

__version__ = '1.0.0'
__author__ = 'Your Name'

__all__ = [
    'DataLoader',
    'create_sample_data',
    'TextPreprocessor',
    'AdvancedPreprocessor',
    'get_preprocessor',
    'FeatureExtractor',
    'get_feature_extractor',
    'SentimentModel',
    'BaseModel',
    'get_model',
    'SentimentPredictor',
    'EnsemblePredictor',
    'setup_logger',
    'print_metrics',
    'validate_input'
]
