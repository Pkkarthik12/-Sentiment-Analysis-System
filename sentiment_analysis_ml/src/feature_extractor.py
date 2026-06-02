"""
Feature extraction for sentiment analysis.
"""

import numpy as np
from typing import Tuple
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from config.config import (
    MAX_FEATURES, MIN_DF, MAX_DF, NGRAM_RANGE, USE_TF_IDF
)
from src.utils import setup_logger

logger = setup_logger(__name__, 'feature_extraction.log')


class FeatureExtractor:
    """Extract features from text data."""
    
    def __init__(self, 
                 max_features: int = MAX_FEATURES,
                 min_df: int = MIN_DF,
                 max_df: float = MAX_DF,
                 ngram_range: Tuple[int, int] = NGRAM_RANGE,
                 use_tfidf: bool = USE_TF_IDF):
        """
        Initialize FeatureExtractor.
        
        Args:
            max_features: Maximum number of features
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            ngram_range: N-gram range (min, max)
            use_tfidf: Use TF-IDF if True, else use CountVectorizer
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.use_tfidf = use_tfidf
        self.logger = logger
        
        # Initialize vectorizer
        if use_tfidf:
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                min_df=min_df,
                max_df=max_df,
                ngram_range=ngram_range,
                lowercase=True,
                stop_words='english'
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                min_df=min_df,
                max_df=max_df,
                ngram_range=ngram_range,
                lowercase=True,
                stop_words='english'
            )
        
        self.feature_names = None
        self.logger.info(f"FeatureExtractor initialized - {'TF-IDF' if use_tfidf else 'Count'}")
    
    def fit(self, X: np.ndarray) -> None:
        """
        Fit vectorizer on training data.
        
        Args:
            X: Training text data
        """
        try:
            self.vectorizer.fit(X)
            self.feature_names = self.vectorizer.get_feature_names_out()
            self.logger.info(f"Vectorizer fitted with {len(self.feature_names)} features")
        except Exception as e:
            self.logger.error(f"Error fitting vectorizer: {str(e)}")
            raise
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform text data to feature vectors.
        
        Args:
            X: Text data
            
        Returns:
            Feature matrix (sparse or dense)
        """
        try:
            features = self.vectorizer.transform(X)
            self.logger.debug(f"Transformed {len(X)} samples to shape {features.shape}")
            return features
        except Exception as e:
            self.logger.error(f"Error transforming data: {str(e)}")
            raise
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            X: Text data
            
        Returns:
            Feature matrix
        """
        try:
            features = self.vectorizer.fit_transform(X)
            self.feature_names = self.vectorizer.get_feature_names_out()
            self.logger.info(f"Fit-transform completed: shape {features.shape}")
            return features
        except Exception as e:
            self.logger.error(f"Error in fit_transform: {str(e)}")
            raise
    
    def get_feature_names(self) -> np.ndarray:
        """
        Get feature names.
        
        Returns:
            Array of feature names
        """
        return self.feature_names
    
    def get_top_features(self, n: int = 20) -> dict:
        """
        Get top features by frequency.
        
        Args:
            n: Number of top features
            
        Returns:
            Dictionary of top features
        """
        if self.feature_names is None:
            return {}
        
        if hasattr(self.vectorizer, 'idf_'):  # TF-IDF
            feature_scores = dict(zip(self.feature_names, self.vectorizer.idf_))
        else:  # Count Vectorizer
            feature_scores = dict(zip(self.feature_names, [1]*len(self.feature_names)))
        
        top_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return dict(top_features)
    
    def get_vocabulary_size(self) -> int:
        """
        Get size of vocabulary.
        
        Returns:
            Vocabulary size
        """
        if self.feature_names is None:
            return 0
        return len(self.feature_names)


class WordEmbeddingExtractor:
    """Extract features using word embeddings (placeholder for advanced usage)."""
    
    def __init__(self, embedding_dim: int = 100):
        """
        Initialize WordEmbeddingExtractor.
        
        Args:
            embedding_dim: Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self.logger = logger
        self.embeddings = None
    
    def fit(self, X: np.ndarray) -> None:
        """
        Fit embeddings (placeholder).
        
        Args:
            X: Text data
        """
        self.logger.info(f"WordEmbedding fit called with {len(X)} samples")
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform to embeddings (placeholder returning random).
        
        Args:
            X: Text data
            
        Returns:
            Embedding matrix
        """
        return np.random.rand(len(X), self.embedding_dim)


def get_feature_extractor(method: str = 'tfidf', **kwargs) -> FeatureExtractor:
    """
    Factory function to get feature extractor.
    
    Args:
        method: Extraction method ('tfidf' or 'count')
        **kwargs: Additional arguments
        
    Returns:
        FeatureExtractor instance
    """
    use_tfidf = method.lower() == 'tfidf'
    return FeatureExtractor(use_tfidf=use_tfidf, **kwargs)
