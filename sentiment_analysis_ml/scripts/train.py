#!/usr/bin/env python
"""
Training script for sentiment analysis model.
"""

import argparse
import sys
from pathlib import Path
import joblib
import numpy as np

from src.data_loader import DataLoader, create_sample_data
from src.preprocessor import get_preprocessor
from src.feature_extractor import get_feature_extractor
from src.model import get_model
from src.utils import setup_logger, print_metrics, get_timestamp
from config.config import MODEL_DIR, DATA_DIR, RAW_DATA_DIR

logger = setup_logger(__name__, 'training_run.log')


def train_pipeline(data_path: str, 
                   model_type: str = 'logistic_regression',
                   output_dir: str = None,
                   use_hyperparameter_tuning: bool = False,
                   advanced_preprocessing: bool = False):
    """
    Complete training pipeline.
    
    Args:
        data_path: Path to training data
        model_type: Type of model to train
        output_dir: Output directory for models
        use_hyperparameter_tuning: Whether to use GridSearch
        advanced_preprocessing: Use advanced preprocessing
    """
    output_dir = Path(output_dir) if output_dir else MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*60)
    logger.info("SENTIMENT ANALYSIS MODEL TRAINING")
    logger.info("="*60)
    logger.info(f"Model Type: {model_type}")
    logger.info(f"Hyperparameter Tuning: {use_hyperparameter_tuning}")
    logger.info(f"Advanced Preprocessing: {advanced_preprocessing}")
    
    # Load data
    logger.info("\n[1/5] Loading data...")
    loader = DataLoader(data_path)
    X_train, X_test, y_train, y_test = loader.load_and_split()
    
    logger.info(f"Loaded {len(X_train)} training samples")
    logger.info(f"Loaded {len(X_test)} test samples")
    logger.info(f"Label distribution (train): {np.bincount(y_train.astype(int))}")
    
    # Preprocessing
    logger.info("\n[2/5] Preprocessing text data...")
    preprocessor = get_preprocessor(advanced=advanced_preprocessing)
    X_train_processed = preprocessor.batch_process(X_train)
    X_test_processed = preprocessor.batch_process(X_test)
    
    logger.info(f"Preprocessing completed for {len(X_train_processed)} samples")
    
    # Feature extraction
    logger.info("\n[3/5] Extracting features...")
    feature_extractor = get_feature_extractor(method='tfidf')
    X_train_features = feature_extractor.fit_transform(X_train_processed)
    X_test_features = feature_extractor.transform(X_test_processed)
    
    logger.info(f"Feature extraction completed")
    logger.info(f"Feature matrix shape: {X_train_features.shape}")
    logger.info(f"Vocabulary size: {feature_extractor.get_vocabulary_size()}")
    
    # Save vectorizer
    vectorizer_path = output_dir / 'vectorizer.pkl'
    joblib.dump(feature_extractor.vectorizer, vectorizer_path)
    logger.info(f"Vectorizer saved to {vectorizer_path}")
    
    # Model training
    logger.info("\n[4/5] Training model...")
    model = get_model(model_type)
    
    if use_hyperparameter_tuning:
        logger.info("Running hyperparameter tuning...")
        tuning_results = model.hyperparameter_tuning(X_train_features, y_train)
        logger.info(f"Best parameters: {tuning_results['best_params']}")
        logger.info(f"Best CV score: {tuning_results['best_score']:.4f}")
    else:
        model.train(X_train_features, y_train)
    
    # Cross-validation
    logger.info("Running 5-fold cross-validation...")
    cv_scores = model.cross_validate(X_train_features, y_train)
    print_metrics(cv_scores, "Cross-Validation Results")
    
    # Save model
    model_path = output_dir / f'model_{model_type}_{get_timestamp()}.pkl'
    model.save(str(model_path))
    logger.info(f"Model saved to {model_path}")
    
    # Evaluation
    logger.info("\n[5/5] Evaluating model...")
    eval_metrics = model.evaluate(X_test_features, y_test)
    print_metrics(eval_metrics, f"Test Set Evaluation ({model_type})")
    
    # Detailed evaluation
    detailed_eval = model.get_detailed_evaluation(X_test_features, y_test)
    logger.info("\nDetailed Classification Report:")
    logger.info(detailed_eval['classification_report'])
    
    # Save metadata
    metadata = {
        'model_type': model_type,
        'model_path': str(model_path),
        'vectorizer_path': str(vectorizer_path),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'feature_count': feature_extractor.get_vocabulary_size(),
        'preprocessing': 'advanced' if advanced_preprocessing else 'standard',
        'hyperparameter_tuning': use_hyperparameter_tuning,
        'test_metrics': eval_metrics,
        'cv_metrics': cv_scores,
        'timestamp': get_timestamp()
    }
    
    import json
    metadata_path = output_dir / f'metadata_{model_type}_{get_timestamp()}.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Metadata saved to {metadata_path}")
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETED SUCCESSFULLY")
    logger.info("="*60)
    
    return {
        'model_path': str(model_path),
        'vectorizer_path': str(vectorizer_path),
        'metadata_path': str(metadata_path),
        'metrics': eval_metrics
    }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train sentiment analysis model')
    
    parser.add_argument('--data', type=str, default=None,
                        help='Path to training data CSV')
    parser.add_argument('--model', type=str, default='logistic_regression',
                        choices=['logistic_regression', 'random_forest', 'svm'],
                        help='Model type to train')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for models')
    parser.add_argument('--tune', action='store_true',
                        help='Enable hyperparameter tuning')
    parser.add_argument('--advanced', action='store_true',
                        help='Use advanced preprocessing')
    parser.add_argument('--sample', action='store_true',
                        help='Create and use sample data')
    
    args = parser.parse_args()
    
    # Handle sample data
    if args.sample:
        logger.info("Creating sample data...")
        sample_path = RAW_DATA_DIR / 'sample.csv'
        create_sample_data(str(sample_path))
        data_path = str(sample_path)
    else:
        data_path = args.data
    
    if not data_path:
        logger.error("Please provide --data path or use --sample flag")
        sys.exit(1)
    
    try:
        results = train_pipeline(
            data_path=data_path,
            model_type=args.model,
            output_dir=args.output,
            use_hyperparameter_tuning=args.tune,
            advanced_preprocessing=args.advanced
        )
        
        logger.info("\nTraining Results:")
        logger.info(f"Model saved to: {results['model_path']}")
        logger.info(f"Vectorizer saved to: {results['vectorizer_path']}")
        logger.info(f"Test Accuracy: {results['metrics']['accuracy']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
