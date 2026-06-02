# Contributing to Sentiment Analysis ML

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing.

## Code of Conduct

Be respectful and professional in all interactions. This project is committed to providing a welcoming environment for all contributors.

## How to Contribute

### 1. Fork and Clone
```bash
git clone https://github.com/yourusername/sentiment_analysis_ml.git
cd sentiment_analysis_ml
```

### 2. Create a Branch
```bash
git checkout -b feature/your-feature-name
```

### 3. Make Changes
- Follow PEP 8 style guidelines
- Add docstrings to functions and classes
- Write unit tests for new functionality
- Update documentation as needed

### 4. Test Your Changes
```bash
pytest tests/ --cov=src
```

### 5. Commit and Push
```bash
git commit -m "Description of your changes"
git push origin feature/your-feature-name
```

### 6. Create Pull Request
Submit a pull request with a clear description of changes and why they're needed.

## Code Style

- Use PEP 8 conventions
- Maximum line length: 100 characters
- Use type hints for function arguments and returns
- Add docstrings to all public functions

Example:
```python
def process_text(text: str, lowercase: bool = True) -> str:
    """
    Process text data.
    
    Args:
        text: Input text to process
        lowercase: Whether to convert to lowercase
        
    Returns:
        Processed text string
    """
    if lowercase:
        text = text.lower()
    return text
```

## Testing

All new features must include tests:
- Unit tests in `tests/` directory
- Test file naming: `test_*.py`
- Minimum 80% code coverage

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Documentation

- Update README.md for user-facing changes
- Add docstrings to code
- Include examples for new features
- Update CHANGELOG.md

## Reporting Issues

Use GitHub Issues to report bugs:
- Clear, descriptive title
- Detailed description of the issue
- Steps to reproduce
- Expected vs actual behavior
- Environment information (Python version, OS, etc.)

## Feature Requests

Submit feature requests as GitHub Issues with:
- Clear description of the feature
- Use case and benefits
- Possible implementation approach
- Examples if applicable

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Feel free to open an issue or discussion for questions about contributing.

Thank you for contributing to this project!
