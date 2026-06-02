#!/usr/bin/env python
"""
Prediction script for sentiment analysis.
"""

import argparse
import json
from pathlib import Path
from src.predictor import SentimentPredictor
from src.utils import setup_logger, clean_text_for_display

logger = setup_logger(__name__, 'prediction.log')


def predict_single(model_path: str, text: str, vectorizer_path: str = None):
    """
    Predict sentiment for single text.
    
    Args:
        model_path: Path to trained model
        text: Input text
        vectorizer_path: Path to vectorizer
    """
    logger.info(f"Loading model from {model_path}")
    
    try:
        predictor = SentimentPredictor(model_path, vectorizer_path)
        
        print("\n" + "="*60)
        print("SENTIMENT PREDICTION")
        print("="*60)
        
        print(f"\nInput Text:")
        print(f"  {clean_text_for_display(text, max_length=200)}")
        
        prediction = predictor.predict(text)
        
        if prediction.get('error'):
            print(f"\nError: {prediction['error']}")
        else:
            print(f"\nPrediction Results:")
            print(f"  Sentiment: {prediction['sentiment'].upper()}")
            print(f"  Confidence: {prediction['confidence']:.2%}")
            
            print(f"\nProbability Distribution:")
            for sentiment, prob in prediction['probabilities'].items():
                bar_length = int(prob * 30)
                bar = "█" * bar_length + "░" * (30 - bar_length)
                print(f"  {sentiment:.<15} {bar} {prob:.2%}")
        
        print("\n" + "="*60 + "\n")
        
        return prediction
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        print(f"Error: {str(e)}")
        return None


def predict_batch(model_path: str, texts_file: str, vectorizer_path: str = None):
    """
    Predict sentiment for multiple texts from file.
    
    Args:
        model_path: Path to trained model
        texts_file: File with texts (one per line)
        vectorizer_path: Path to vectorizer
    """
    logger.info(f"Loading model from {model_path}")
    logger.info(f"Loading texts from {texts_file}")
    
    try:
        predictor = SentimentPredictor(model_path, vectorizer_path)
        
        # Load texts
        with open(texts_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Loaded {len(texts)} texts")
        
        # Predict
        print(f"\nProcessing {len(texts)} texts...")
        predictions = predictor.predict_batch(texts)
        
        # Summary
        summary = predictor.get_prediction_summary(predictions)
        
        print("\n" + "="*60)
        print("BATCH PREDICTION SUMMARY")
        print("="*60)
        print(f"Total predictions: {summary['total_predictions']}")
        print(f"Successful: {summary['successful']}")
        print(f"Failed: {summary['failed']}")
        print(f"\nSentiment Distribution:")
        for sentiment, count in summary['sentiment_distribution'].items():
            pct = (count / summary['successful'] * 100) if summary['successful'] > 0 else 0
            print(f"  {sentiment:.<15} {count:>5} ({pct:.1f}%)")
        print(f"\nConfidence Statistics:")
        print(f"  Average: {summary['average_confidence']:.2%}")
        print(f"  Min: {summary['min_confidence']:.2%}")
        print(f"  Max: {summary['max_confidence']:.2%}")
        print("="*60 + "\n")
        
        # Save results
        results_file = Path(texts_file).stem + '_predictions.json'
        with open(results_file, 'w') as f:
            json.dump({
                'summary': summary,
                'predictions': predictions
            }, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
        print(f"Results saved to {results_file}\n")
        
        return predictions, summary
        
    except FileNotFoundError:
        logger.error(f"File not found: {texts_file}")
        print(f"Error: File not found - {texts_file}")
        return None, None
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        print(f"Error: {str(e)}")
        return None, None


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Make sentiment predictions')
    
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--vectorizer', type=str, default=None,
                        help='Path to vectorizer (optional)')
    parser.add_argument('--text', type=str, default=None,
                        help='Single text to predict')
    parser.add_argument('--file', type=str, default=None,
                        help='File with texts to predict (one per line)')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode')
    
    args = parser.parse_args()
    
    # Check model exists
    if not Path(args.model).exists():
        print(f"Error: Model file not found - {args.model}")
        return
    
    # Single prediction
    if args.text:
        predict_single(args.model, args.text, args.vectorizer)
    
    # Batch prediction
    elif args.file:
        predict_batch(args.model, args.file, args.vectorizer)
    
    # Interactive mode
    elif args.interactive:
        print("\n" + "="*60)
        print("INTERACTIVE SENTIMENT PREDICTION")
        print("="*60)
        print("Enter text to analyze (type 'quit' to exit)\n")
        
        predictor = SentimentPredictor(args.model, args.vectorizer)
        
        while True:
            try:
                text = input(">> ").strip()
                
                if text.lower() == 'quit':
                    break
                
                if not text:
                    continue
                
                prediction = predictor.predict(text)
                
                if not prediction.get('error'):
                    sentiment = prediction['sentiment'].upper()
                    confidence = prediction['confidence']
                    print(f"<< {sentiment} ({confidence:.0%} confidence)\n")
                else:
                    print(f"<< Error: {prediction['error']}\n")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"<< Error: {str(e)}\n")
        
        print("\nExiting interactive mode.\n")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
