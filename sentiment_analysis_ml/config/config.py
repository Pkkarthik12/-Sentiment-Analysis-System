"""
Configuration settings for sentiment analysis ML project.
"""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODEL_DIR = BASE_DIR / 'models'
LOG_DIR = BASE_DIR / 'logs'

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data parameters
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
RANDOM_STATE = 42

# Text preprocessing parameters
MIN_DF = 2  # Minimum document frequency for features
MAX_DF = 0.8  # Maximum document frequency for features
MAX_FEATURES = 5000  # Maximum number of features
LOWERCASE = True
REMOVE_STOPWORDS = True
REMOVE_PUNCTUATION = True

# Model parameters
MODEL_TYPE = 'svm'  # Options: 'logistic_regression', 'random_forest', 'svm'
CV_FOLDS = 5  # Number of cross-validation folds

# Hyperparameters for different models
LOGISTIC_REGRESSION_PARAMS = {
    'C': [0.1, 1.0, 10.0],
    'max_iter': [200, 500],
    'solver': ['lbfgs', 'saga']
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

SVM_PARAMS = {
    'C': [0.1, 1.0, 10.0],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

# Training parameters
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

# Feature extraction
USE_TF_IDF = True
NGRAM_RANGE = (1, 2)  # Unigrams and bigrams

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Class labels
SENTIMENT_LABELS = {
    0: 'negative',
    1: 'neutral',
    2: 'positive'
}

LABEL_TO_ID = {v: k for k, v in SENTIMENT_LABELS.items()}

# Threshold for binary classification
BINARY_THRESHOLD = 0.5

# Model evaluation metrics to track
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Device
DEVICE = 'cpu'  # Options: 'cpu', 'cuda'

# Version
VERSION = '1.0.0'
