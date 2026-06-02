"""
Inference engine for sentiment analysis predictions.
"""

import numpy as np
import joblib
from pathlib import Path
from typing import Dict, List, Any, Tuple
from src.preprocessor import TextPreprocessor, get_preprocessor
from src.utils import setup_logger, validate_input
from config.config import SENTIMENT_LABELS

logger = setup_logger(__name__, 'inference.log')


class SentimentPredictor:
    """Prediction engine for sentiment analysis."""
    
    def __init__(self, 
                 model_path: str,
                 vectorizer_path: str = None,
                 preprocessor: TextPreprocessor = None):
        """
        Initialize SentimentPredictor.
        
        Args:
            model_path: Path to trained model
            vectorizer_path: Path to fitted vectorizer
            preprocessor: TextPreprocessor instance
        """
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path) if vectorizer_path else self.model_path.parent / 'vectorizer.pkl'
        self.logger = logger
        
        # Load model and vectorizer
        self.model = self._load_model()
        self.vectorizer = self._load_vectorizer()
        
        # Initialize preprocessor
        self.preprocessor = preprocessor or get_preprocessor(advanced=False)
        
        self.logger.info("SentimentPredictor initialized successfully")
    
    def _load_model(self):
        """Load trained model from disk."""
        try:
            model = joblib.load(self.model_path)
            self.logger.info(f"Model loaded from {self.model_path}")
            return model
        except FileNotFoundError:
            self.logger.error(f"Model file not found: {self.model_path}")
            raise
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def _load_vectorizer(self):
        """Load fitted vectorizer from disk."""
        try:
            vectorizer = joblib.load(self.vectorizer_path)
            self.logger.info(f"Vectorizer loaded from {self.vectorizer_path}")
            return vectorizer
        except FileNotFoundError:
            self.logger.error(f"Vectorizer file not found: {self.vectorizer_path}")
            raise
        except Exception as e:
            self.logger.error(f"Error loading vectorizer: {str(e)}")
            raise
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess input text.
        
        Args:
            text: Raw text input
            
        Returns:
            Preprocessed text
        """
        return self.preprocessor.process(text)
    
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction and confidence
        """
        # Validate input
        is_valid, error_msg = validate_input(text)
        if not is_valid:
            return {
                'sentiment': 'error',
                'label': -1,
                'confidence': 0.0,
                'error': error_msg
            }
        
        try:
            # Preprocess text
            processed_text = self.preprocess_text(text)
            
            if not processed_text:
                return {
                    'sentiment': 'error',
                    'label': -1,
                    'confidence': 0.0,
                    'error': 'Text became empty after preprocessing'
                }
            
            # Vectorize
            X_vectorized = self.vectorizer.transform([processed_text])
            
            # Predict
            prediction = self.model.predict(X_vectorized)[0]
            
            # Get probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_vectorized)[0]
                confidence = float(np.max(probabilities))
            else:
                probabilities = [0.0] * len(SENTIMENT_LABELS)
                confidence = 0.5
            
            sentiment_label = SENTIMENT_LABELS.get(int(prediction), 'unknown')
            
            result = {
                'text': text,
                'preprocessed_text': processed_text,
                'sentiment': sentiment_label,
                'label': int(prediction),
                'confidence': confidence,
                'probabilities': {
                    SENTIMENT_LABELS.get(i, 'unknown'): float(prob)
                    for i, prob in enumerate(probabilities)
                }
            }
            
            self.logger.info(f"Prediction: {sentiment_label} (confidence: {confidence:.4f})")
            return result
            
        except Exception as e:
            self.logger.error(f"Error during prediction: {str(e)}")
            return {
                'sentiment': 'error',
                'label': -1,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of prediction dictionaries
        """
        predictions = []
        for text in texts:
            predictions.append(self.predict(text))
        
        self.logger.info(f"Batch prediction completed for {len(texts)} texts")
        return predictions
    
    def get_prediction_summary(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get summary statistics for batch predictions.
        
        Args:
            predictions: List of predictions
            
        Returns:
            Summary dictionary
        """
        sentiments = [p.get('sentiment') for p in predictions if p.get('error') is None]
        confidences = [p.get('confidence', 0) for p in predictions if p.get('error') is None]
        
        summary = {
            'total_predictions': len(predictions),
            'successful': len(sentiments),
            'failed': len(predictions) - len(sentiments),
            'sentiment_distribution': {
                'positive': sentiments.count('positive'),
                'neutral': sentiments.count('neutral'),
                'negative': sentiments.count('negative')
            },
            'average_confidence': float(np.mean(confidences)) if confidences else 0.0,
            'min_confidence': float(np.min(confidences)) if confidences else 0.0,
            'max_confidence': float(np.max(confidences)) if confidences else 0.0
        }
        
        return summary
    
    def update_preprocessor(self, preprocessor: TextPreprocessor) -> None:
        """
        Update the preprocessor.
        
        Args:
            preprocessor: New preprocessor instance
        """
        self.preprocessor = preprocessor
        self.logger.info("Preprocessor updated")
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Set confidence threshold for predictions.
        
        Args:
            threshold: Confidence threshold (0-1)
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.confidence_threshold = threshold
        self.logger.info(f"Confidence threshold set to {threshold}")


class EnsemblePredictor:
    """Ensemble predictor combining multiple models."""
    
    def __init__(self, model_paths: List[str], vectorizer_paths: List[str] = None):
        """
        Initialize EnsemblePredictor.
        
        Args:
            model_paths: List of model paths
            vectorizer_paths: List of vectorizer paths
        """
        self.predictors = []
        self.logger = logger
        
        for i, model_path in enumerate(model_paths):
            vectorizer_path = vectorizer_paths[i] if vectorizer_paths else None
            predictor = SentimentPredictor(model_path, vectorizer_path)
            self.predictors.append(predictor)
        
        self.logger.info(f"EnsemblePredictor initialized with {len(self.predictors)} models")
    
    def predict(self, text: str, voting: str = 'majority') -> Dict[str, Any]:
        """
        Predict using ensemble voting.
        
        Args:
            text: Input text
            voting: Voting strategy ('majority', 'average')
            
        Returns:
            Ensemble prediction
        """
        predictions = [p.predict(text) for p in self.predictors]
        
        if voting == 'majority':
            labels = [p['label'] for p in predictions if p.get('error') is None]
            if labels:
                from collections import Counter
                most_common = Counter(labels).most_common(1)[0]
                label = most_common[0]
                confidence = most_common[1] / len(labels)
            else:
                label = -1
                confidence = 0.0
        else:  # average
            confidences = [p.get('confidence', 0) for p in predictions if p.get('error') is None]
            labels = [p['label'] for p in predictions if p.get('error') is None]
            
            if labels:
                label = round(np.mean(labels))
                confidence = np.mean(confidences)
            else:
                label = -1
                confidence = 0.0
        
        sentiment = SENTIMENT_LABELS.get(int(label), 'unknown')
        
        return {
            'text': text,
            'sentiment': sentiment,
            'label': int(label),
            'confidence': float(confidence),
            'ensemble_size': len(self.predictors),
            'voting_method': voting,
            'individual_predictions': predictions
        }
