"""
Model training and evaluation for sentiment analysis.
"""

import numpy as np
from typing import Dict, Tuple, Any, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve
)
import joblib
from pathlib import Path

from config.config import (
    MODEL_TYPE, CV_FOLDS, LOGISTIC_REGRESSION_PARAMS,
    RANDOM_FOREST_PARAMS, SVM_PARAMS, MODEL_DIR
)
from src.utils import setup_logger, print_metrics

logger = setup_logger(__name__, 'model_training.log')


class BaseModel:
    """Base model class for sentiment analysis."""
    
    def __init__(self, model_type: str = MODEL_TYPE):
        """
        Initialize BaseModel.
        
        Args:
            model_type: Type of model to use
        """
        self.model_type = model_type
        self.model = None
        self.logger = logger
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Initialize the model based on model_type."""
        if self.model_type == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.logger.info(f"Model initialized: {self.model_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        try:
            self.model.fit(X_train, y_train)
            self.logger.info(f"Model trained successfully")
        except Exception as e:
            self.logger.error(f"Error during training: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature data
            
        Returns:
            Predicted labels
        """
        if self.model is None:
            raise ValueError("Model not trained")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities.
        
        Args:
            X: Feature data
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # For SVM with probability=False, approximate using decision_function
            scores = self.model.decision_function(X)
            return (scores - scores.min()) / (scores.max() - scores.min())
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        self.logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = CV_FOLDS) -> Dict[str, np.ndarray]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature data
            y: Labels
            cv: Number of folds
            
        Returns:
            Dictionary with CV scores
        """
        try:
            scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
            cv_results = cross_validate(self.model, X, y, cv=cv, scoring=scoring)
            
            summary = {
                'accuracy': cv_results['test_accuracy'].mean(),
                'precision': cv_results['test_precision_weighted'].mean(),
                'recall': cv_results['test_recall_weighted'].mean(),
                'f1': cv_results['test_f1_weighted'].mean()
            }
            
            self.logger.info(f"Cross-validation results: {summary}")
            return summary
        except Exception as e:
            self.logger.error(f"Error during cross-validation: {str(e)}")
            raise
    
    def save(self, filepath: str) -> None:
        """
        Save model to disk.
        
        Args:
            filepath: Path to save model
        """
        try:
            joblib.dump(self.model, filepath)
            self.logger.info(f"Model saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Error saving model: {str(e)}")
            raise
    
    def load(self, filepath: str) -> None:
        """
        Load model from disk.
        
        Args:
            filepath: Path to model file
        """
        try:
            self.model = joblib.load(filepath)
            self.logger.info(f"Model loaded from {filepath}")
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def get_feature_importance(self, feature_names: np.ndarray = None) -> Optional[Dict[str, float]]:
        """
        Get feature importance (if available).
        
        Args:
            feature_names: Names of features
            
        Returns:
            Dictionary of feature importances
        """
        if not hasattr(self.model, 'feature_importances_'):
            return None
        
        importances = self.model.feature_importances_
        
        if feature_names is None:
            return {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
        
        return dict(zip(feature_names, importances))


class SentimentModel(BaseModel):
    """Specialized model for sentiment analysis."""
    
    def __init__(self, model_type: str = 'logistic_regression'):
        """
        Initialize SentimentModel.
        
        Args:
            model_type: Type of model ('logistic_regression', 'random_forest', 'svm')
        """
        super().__init__(model_type)
        self.grid_search = None
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Dictionary with best parameters and score
        """
        # Select parameters based on model type
        if self.model_type == 'logistic_regression':
            params = LOGISTIC_REGRESSION_PARAMS
        elif self.model_type == 'random_forest':
            params = RANDOM_FOREST_PARAMS
        elif self.model_type == 'svm':
            params = SVM_PARAMS
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        try:
            self.grid_search = GridSearchCV(
                self.model, 
                params, 
                cv=CV_FOLDS,
                n_jobs=-1,
                verbose=1,
                scoring='f1_weighted'
            )
            
            self.grid_search.fit(X_train, y_train)
            self.model = self.grid_search.best_estimator_
            
            results = {
                'best_params': self.grid_search.best_params_,
                'best_score': self.grid_search.best_score_,
                'cv_results': self.grid_search.cv_results_
            }
            
            self.logger.info(f"Best parameters: {results['best_params']}")
            self.logger.info(f"Best CV score: {results['best_score']:.4f}")
            
            return results
        except Exception as e:
            self.logger.error(f"Error during hyperparameter tuning: {str(e)}")
            raise
    
    def get_detailed_evaluation(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Get detailed evaluation report.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with detailed metrics
        """
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        evaluation = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return evaluation


def get_model(model_type: str = MODEL_TYPE) -> SentimentModel:
    """
    Factory function to get model instance.
    
    Args:
        model_type: Type of model
        
    Returns:
        SentimentModel instance
    """
    return SentimentModel(model_type)
