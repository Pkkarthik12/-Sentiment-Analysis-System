"""
Text preprocessing utilities for sentiment analysis.
"""

import re
import string
from typing import List
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from config.config import (
    REMOVE_STOPWORDS, REMOVE_PUNCTUATION, LOWERCASE
)
from src.utils import setup_logger

logger = setup_logger(__name__, 'preprocessing.log')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class TextPreprocessor:
    """Text preprocessing for sentiment analysis."""
    
    def __init__(self, 
                 lowercase: bool = LOWERCASE,
                 remove_punctuation: bool = REMOVE_PUNCTUATION,
                 remove_stopwords: bool = REMOVE_STOPWORDS):
        """
        Initialize TextPreprocessor.
        
        Args:
            lowercase: Convert to lowercase
            remove_punctuation: Remove punctuation marks
            remove_stopwords: Remove stopwords
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.stopwords = set(stopwords.words('english')) if remove_stopwords else set()
        self.logger = logger
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing HTML tags, URLs, and special characters.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_special_characters(self, text: str) -> str:
        """
        Remove special characters and numbers.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove special characters except spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        try:
            tokens = word_tokenize(text)
            return tokens
        except Exception as e:
            self.logger.warning(f"Tokenization error: {str(e)}")
            return text.split()
    
    def remove_stopwords_text(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered tokens
        """
        if not self.remove_stopwords:
            return tokens
        
        return [token for token in tokens if token.lower() not in self.stopwords]
    
    def process(self, text: str) -> str:
        """
        Complete preprocessing pipeline.
        
        Args:
            text: Raw text
            
        Returns:
            Processed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove special characters
        if self.remove_punctuation:
            text = self.remove_special_characters(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        tokens = self.remove_stopwords_text(tokens)
        
        # Rejoin tokens
        text = ' '.join(tokens)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def batch_process(self, texts: List[str]) -> List[str]:
        """
        Process multiple texts.
        
        Args:
            texts: List of texts to process
            
        Returns:
            List of processed texts
        """
        processed = []
        for i, text in enumerate(texts):
            try:
                processed.append(self.process(text))
            except Exception as e:
                self.logger.warning(f"Error processing text {i}: {str(e)}")
                processed.append("")
        
        return processed


class AdvancedPreprocessor(TextPreprocessor):
    """Advanced text preprocessing with additional features."""
    
    def expand_contractions(self, text: str) -> str:
        """
        Expand English contractions.
        
        Args:
            text: Text with contractions
            
        Returns:
            Text with expanded contractions
        """
        contractions_dict = {
            "can't": "cannot",
            "won't": "will not",
            "n't": " not",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would",
            "'m": " am"
        }
        
        for contraction, expansion in contractions_dict.items():
            text = re.sub(contraction, expansion, text, flags=re.IGNORECASE)
        
        return text
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens (requires WordNetLemmatizer).
        
        Args:
            tokens: List of tokens
            
        Returns:
            Lemmatized tokens
        """
        try:
            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            return [lemmatizer.lemmatize(token) for token in tokens]
        except Exception as e:
            self.logger.warning(f"Lemmatization error: {str(e)}")
            return tokens
    
    def advanced_process(self, text: str) -> str:
        """
        Advanced preprocessing with contractions and lemmatization.
        
        Args:
            text: Raw text
            
        Returns:
            Processed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Expand contractions
        text = self.expand_contractions(text)
        
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove special characters
        if self.remove_punctuation:
            text = self.remove_special_characters(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Lemmatize
        tokens = self.lemmatize(tokens)
        
        # Remove stopwords
        tokens = self.remove_stopwords_text(tokens)
        
        # Rejoin
        text = ' '.join(tokens)
        
        return text


def get_preprocessor(advanced: bool = False) -> TextPreprocessor:
    """
    Factory function to get preprocessor instance.
    
    Args:
        advanced: Whether to use advanced preprocessor
        
    Returns:
        Preprocessor instance
    """
    if advanced:
        return AdvancedPreprocessor()
    return TextPreprocessor()
