# Sentiment Analysis ML Project

A production-ready machine learning project for sentiment classification using NLP techniques. This project demonstrates best practices in machine learning engineering, including data preprocessing, model training, evaluation, and deployment preparation.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Configuration](#configuration)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **Data Preprocessing**: Cleaning, tokenization, and feature extraction
- **Multiple Models**: Logistic Regression, Random Forest, and SVM implementations
- **Model Evaluation**: Comprehensive metrics (accuracy, precision, recall, F1)
- **Cross-validation**: K-fold cross-validation for robust evaluation
- **Hyperparameter Tuning**: Grid search for optimal parameters
- **Visualization**: Training curves, confusion matrices, and feature importance
- **Unit Tests**: Comprehensive test coverage
- **Configuration Management**: Easy configuration through config files
- **Production Ready**: Model serialization and API-ready structure

## 📁 Project Structure

```
sentiment_analysis_ml/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading utilities
│   ├── preprocessor.py         # Text preprocessing pipeline
│   ├── feature_extractor.py    # Feature extraction (TF-IDF, embeddings)
│   ├── model.py                # Model training and evaluation
│   ├── predictor.py            # Inference engine
│   └── utils.py                # Helper functions
├── data/
│   ├── raw/                    # Original dataset
│   ├── processed/              # Cleaned and preprocessed data
│   └── sample.csv              # Sample data for testing
├── models/
│   ├── vectorizer.pkl          # Fitted TF-IDF vectorizer
│   ├── model.pkl               # Trained model
│   └── config.json             # Model metadata
├── tests/
│   ├── __init__.py
│   ├── test_preprocessor.py    # Unit tests for preprocessing
│   ├── test_model.py           # Unit tests for model
│   └── test_data_loader.py     # Unit tests for data loading
├── notebooks/
│   └── exploration.ipynb       # EDA and experimentation
├── config/
│   ├── __init__.py
│   └── config.py               # Configuration settings
├── scripts/
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Model evaluation
│   └── predict.py              # Inference script
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup
├── .gitignore                  # Git ignore file
└── README.md                   # This file

```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/sentiment_analysis_ml.git
   cd sentiment_analysis_ml
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

## ⚡ Quick Start

### Training a Model

```python
from src.data_loader import DataLoader
from src.model import SentimentModel

# Load data
loader = DataLoader('data/raw/reviews.csv')
X_train, X_test, y_train, y_test = loader.load_and_split()

# Train model
model = SentimentModel(model_type='logistic_regression')
model.train(X_train, y_train)

# Evaluate
metrics = model.evaluate(X_test, y_test)
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

### Using Pre-trained Model

```python
from src.predictor import SentimentPredictor

predictor = SentimentPredictor('models/model.pkl')
prediction = predictor.predict("This product is amazing!")
print(f"Sentiment: {prediction['sentiment']}, Confidence: {prediction['confidence']:.2%}")
```

### Command Line Usage

**Train a new model:**
```bash
python scripts/train.py --model logistic_regression --data data/raw/reviews.csv --output models/
```

**Evaluate model:**
```bash
python scripts/evaluate.py --model models/model.pkl --test-data data/processed/test.csv
```

**Make predictions:**
```bash
python scripts/predict.py --model models/model.pkl --text "Excellent service!"
```

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.89 | 0.88 | 0.90 | 0.89 |
| Random Forest | 0.87 | 0.86 | 0.88 | 0.87 |
| SVM | 0.91 | 0.91 | 0.90 | 0.91 |

*Evaluated on 1000 test samples with 5-fold cross-validation*

## ⚙️ Configuration

Edit `config/config.py` to customize:

```python
# Model parameters
MODEL_TYPE = 'svm'
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.8

# Training parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Paths
DATA_DIR = 'data/'
MODEL_DIR = 'models/'
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_model.py -v
```

## 📈 Model Training Pipeline

1. **Data Loading**: Load and shuffle data
2. **Preprocessing**: Cleaning, tokenization, normalization
3. **Feature Extraction**: TF-IDF vectorization
4. **Model Training**: Train on processed features
5. **Hyperparameter Tuning**: Grid search for optimal parameters
6. **Cross-validation**: K-fold validation
7. **Evaluation**: Comprehensive metrics and visualization
8. **Serialization**: Save model and vectorizer

## 🔍 Data Format

Expected CSV format:
```csv
text,label
"Great movie!",positive
"Worst experience ever",negative
"It was okay",neutral
```

## 📦 Model Deployment

Models are saved in pickle format:
- `vectorizer.pkl` - Fitted TF-IDF vectorizer
- `model.pkl` - Trained classifier

To load in production:
```python
import joblib

vectorizer = joblib.load('models/vectorizer.pkl')
model = joblib.load('models/model.pkl')

# Predict
text_vectorized = vectorizer.transform([text])
prediction = model.predict(text_vectorized)
```

## 🛠️ Development

### Adding a New Model

1. Create a new class in `src/model.py` inheriting from `BaseModel`
2. Implement `train()` and `predict()` methods
3. Add tests in `tests/test_model.py`
4. Update documentation

### Adding New Features

1. Create feature extraction function in `src/feature_extractor.py`
2. Integrate into preprocessing pipeline
3. Test and benchmark performance
4. Document in README

## 📝 Logging

Logs are written to `logs/` directory:
- `training.log` - Training process logs
- `inference.log` - Prediction logs
- `errors.log` - Error logs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 📞 Contact & Support

For issues, questions, or suggestions, please open an issue on GitHub.

## 🙏 Acknowledgments

- Dataset sources and contributors
- Open source libraries: scikit-learn, pandas, numpy
- ML community best practices

---

**Last Updated**: 2024
**Version**: 1.0.0
**Status**: Production Ready
