"""
Example usage of the sentiment analysis ML package.

This file demonstrates how to use the various components
of the sentiment analysis project.
"""

import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import DataLoader, create_sample_data
from src.preprocessor import TextPreprocessor, get_preprocessor
from src.feature_extractor import get_feature_extractor
from src.model import get_model
from src.predictor import SentimentPredictor
from src.utils import print_metrics
from config.config import RAW_DATA_DIR, MODEL_DIR


def example_1_data_loading():
    """Example 1: Load and explore data."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Data Loading and Exploration")
    print("="*60 + "\n")
    
    # Create sample data
    print("Creating sample data...")
    sample_path = RAW_DATA_DIR / 'example_data.csv'
    df = create_sample_data(str(sample_path))
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst 3 samples:")
    print(df.head(3))
    
    # Load with DataLoader
    loader = DataLoader(str(sample_path))
    loader.load_data()
    
    # Get statistics
    stats = loader.get_statistics()
    print(f"\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Get label distribution
    distribution = loader.get_label_distribution()
    print(f"\nLabel Distribution: {distribution}")


def example_2_preprocessing():
    """Example 2: Text preprocessing."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Text Preprocessing")
    print("="*60 + "\n")
    
    sample_texts = [
        "I absolutely LOVE this product! It's amazing!!!",
        "This is terrible. Worst experience ever.",
        "It's okay, nothing special.",
        "Check out http://example.com for more info!",
        "Can't believe it won't work properly..."
    ]
    
    # Standard preprocessing
    print("Standard Preprocessing:")
    print("-" * 60)
    preprocessor = TextPreprocessor()
    
    for text in sample_texts:
        processed = preprocessor.process(text)
        print(f"Original:    {text}")
        print(f"Processed:   {processed}")
        print()


def example_3_feature_extraction():
    """Example 3: Feature extraction."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Feature Extraction")
    print("="*60 + "\n")
    
    # Sample texts
    texts = [
        "This product is amazing!",
        "Terrible quality and service",
        "Average product, nothing special",
        "I love it, absolutely fantastic!",
        "Worst purchase ever made"
    ]
    
    # Preprocess
    preprocessor = get_preprocessor()
    processed_texts = preprocessor.batch_process(texts)
    
    # Extract features
    extractor = get_feature_extractor(method='tfidf')
    features = extractor.fit_transform(processed_texts)
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Vocabulary size: {extractor.get_vocabulary_size()}")
    
    # Top features
    print(f"\nTop 10 features:")
    top_features = extractor.get_top_features(10)
    for feature, score in top_features.items():
        print(f"  {feature}: {score:.4f}")


def example_4_training():
    """Example 4: Model training."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Model Training")
    print("="*60 + "\n")
    
    # Load and prepare data
    print("Loading data...")
    sample_path = RAW_DATA_DIR / 'training_data.csv'
    create_sample_data(str(sample_path))
    
    loader = DataLoader(str(sample_path))
    X_train, X_test, y_train, y_test = loader.load_and_split()
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Preprocess
    print("\nPreprocessing text...")
    preprocessor = get_preprocessor()
    X_train_processed = preprocessor.batch_process(X_train)
    X_test_processed = preprocessor.batch_process(X_test)
    
    # Extract features
    print("Extracting features...")
    extractor = get_feature_extractor()
    X_train_features = extractor.fit_transform(X_train_processed)
    X_test_features = extractor.transform(X_test_processed)
    
    # Train model
    print("Training model...")
    model = get_model(model_type='logistic_regression')
    model.train(X_train_features, y_train)
    
    # Evaluate
    print("\nEvaluating model...")
    metrics = model.evaluate(X_test_features, y_test)
    print_metrics(metrics, "Logistic Regression")


def example_5_prediction():
    """Example 5: Making predictions."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Making Predictions")
    print("="*60 + "\n")
    
    # Sample predictions
    test_texts = [
        "This is the best product ever!",
        "Absolutely terrible, don't buy!",
        "It's okay, average quality.",
        "Amazing experience, highly recommended!",
        "Worst purchase of my life..."
    ]
    
    # Note: This requires a pre-trained model
    # In practice, load your trained model:
    # predictor = SentimentPredictor('models/model.pkl', 'models/vectorizer.pkl')
    
    print("Example predictions (using sample model):")
    print("-" * 60)
    
    # For demonstration, show the structure
    expected_output = {
        'text': 'Sample text',
        'sentiment': 'positive',
        'confidence': 0.95,
        'probabilities': {
            'negative': 0.02,
            'neutral': 0.03,
            'positive': 0.95
        }
    }
    
    print("\nExpected prediction format:")
    for key, value in expected_output.items():
        print(f"  {key}: {value}")


def example_6_cross_validation():
    """Example 6: Cross-validation."""
    print("\n" + "="*60)
    print("EXAMPLE 6: Cross-Validation")
    print("="*60 + "\n")
    
    # Load and prepare data
    sample_path = RAW_DATA_DIR / 'cv_data.csv'
    create_sample_data(str(sample_path))
    
    loader = DataLoader(str(sample_path))
    X_train, _, y_train, _ = loader.load_and_split()
    
    # Preprocess
    preprocessor = get_preprocessor()
    X_train_processed = preprocessor.batch_process(X_train)
    
    # Extract features
    extractor = get_feature_extractor()
    X_train_features = extractor.fit_transform(X_train_processed)
    
    # Cross-validate
    print("Running 5-fold cross-validation...")
    model = get_model(model_type='svm')
    cv_scores = model.cross_validate(X_train_features, y_train, cv=5)
    
    print("\nCross-Validation Results:")
    print_metrics(cv_scores, "SVM with 5-fold CV")


def main():
    """Run all examples."""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  Sentiment Analysis ML - Usage Examples".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    examples = [
        ("Data Loading", example_1_data_loading),
        ("Text Preprocessing", example_2_preprocessing),
        ("Feature Extraction", example_3_feature_extraction),
        ("Model Training", example_4_training),
        ("Predictions", example_5_prediction),
        ("Cross-Validation", example_6_cross_validation),
    ]
    
    for i, (name, func) in enumerate(examples, 1):
        try:
            func()
        except Exception as e:
            print(f"\n⚠️  Example {i} ({name}) encountered an error:")
            print(f"   {str(e)}")
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60 + "\n")
    
    print("Next steps:")
    print("1. Check the README.md for more information")
    print("2. Run the training script: python scripts/train.py --sample")
    print("3. Make predictions: python scripts/predict.py --model <model_path>")
    print("4. Run tests: pytest tests/ -v")
    print("\n")


if __name__ == '__main__':
    main()
