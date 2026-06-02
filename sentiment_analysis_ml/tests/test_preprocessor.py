"""
Unit tests for text preprocessing module.
"""

import pytest
from src.preprocessor import TextPreprocessor, AdvancedPreprocessor


class TestTextPreprocessor:
    """Test cases for TextPreprocessor."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance."""
        return TextPreprocessor()
    
    def test_clean_text(self, preprocessor):
        """Test text cleaning."""
        text = "Check out this URL: <a href='http://example.com'>link</a>"
        cleaned = preprocessor.clean_text(text)
        assert '<a' not in cleaned
        assert 'http' not in cleaned
    
    def test_remove_special_characters(self, preprocessor):
        """Test special character removal."""
        text = "Hello123! @#$ World"
        cleaned = preprocessor.remove_special_characters(text)
        assert '123' not in cleaned
        assert '@' not in cleaned
    
    def test_tokenize(self, preprocessor):
        """Test tokenization."""
        text = "Hello world"
        tokens = preprocessor.tokenize(text)
        assert len(tokens) > 0
        assert 'Hello' in tokens or 'hello' in tokens
    
    def test_remove_stopwords(self, preprocessor):
        """Test stopword removal."""
        tokens = ['the', 'quick', 'brown', 'fox']
        filtered = preprocessor.remove_stopwords_text(tokens)
        assert 'the' not in filtered
        assert 'brown' in filtered
    
    def test_process(self, preprocessor):
        """Test complete processing pipeline."""
        text = "This is a GREAT product! Check it out at http://example.com"
        processed = preprocessor.process(text)
        assert len(processed) > 0
        assert 'http' not in processed
        assert processed.islower()
    
    def test_batch_process(self, preprocessor):
        """Test batch processing."""
        texts = ["Great product!", "Terrible experience", "Average"]
        processed = preprocessor.batch_process(texts)
        assert len(processed) == len(texts)
        assert all(isinstance(t, str) for t in processed)
    
    def test_empty_text(self, preprocessor):
        """Test handling of empty text."""
        text = ""
        processed = preprocessor.process(text)
        assert processed == ""
    
    def test_special_characters_only(self, preprocessor):
        """Test text with only special characters."""
        text = "@#$%^&*()"
        processed = preprocessor.process(text)
        assert processed == ""


class TestAdvancedPreprocessor:
    """Test cases for AdvancedPreprocessor."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create advanced preprocessor instance."""
        return AdvancedPreprocessor()
    
    def test_expand_contractions(self, preprocessor):
        """Test contraction expansion."""
        text = "I can't believe it won't work"
        expanded = preprocessor.expand_contractions(text)
        assert "can't" not in expanded.lower()
        assert "cannot" in expanded.lower()
    
    def test_advanced_process(self, preprocessor):
        """Test advanced processing."""
        text = "I can't believe this is amazing!"
        processed = preprocessor.advanced_process(text)
        assert len(processed) > 0
        assert isinstance(processed, str)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
