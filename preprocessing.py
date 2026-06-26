"""
Task 1: Data Pre-Processing Service
Handles text normalization, stemming, lemmatization, tokenization, and stopword removal
"""
import re
import string
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pickle
import os

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


class PreprocessingService:
    """
    Service for text pre-processing with multiple options:
    - Normalization (lowercasing, punctuation removal, number handling)
    - Tokenization
    - Stopword removal
    - Stemming (Porter Stemmer)
    - Lemmatization (WordNet Lemmatizer)
    """
    
    def __init__(self, config=None):
        self.config = config or {
            'lowercase': True,
            'remove_punctuation': True,
            'remove_numbers': False,
            'remove_stopwords': True,
            'apply_stemming': False,
            'apply_lemmatization': True,
            'min_token_length': 2
        }
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.processed_docs_cache = {}
        
    def normalize(self, text):
        """Apply text normalization"""
        if self.config['lowercase']:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        if self.config['remove_punctuation']:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        if self.config['remove_numbers']:
            text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize(self, text):
        """Tokenize text into words using simple split"""
        # Use simple split as fallback for reliability
        return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from token list"""
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def stem(self, tokens):
        """Apply Porter stemming"""
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize(self, tokens):
        """Apply WordNet lemmatization"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text, use_cache=True):
        """
        Full preprocessing pipeline
        Returns preprocessed tokens
        """
        cache_key = hash(text)
        if use_cache and cache_key in self.processed_docs_cache:
            return self.processed_docs_cache[cache_key]
        
        # Step 1: Normalization
        text = self.normalize(text)
        
        # Step 2: Tokenization
        tokens = self.tokenize(text)
        
        # Step 3: Filter by minimum length
        tokens = [t for t in tokens if len(t) >= self.config['min_token_length']]
        
        # Step 4: Remove stopwords
        if self.config['remove_stopwords']:
            tokens = self.remove_stopwords(tokens)
        
        # Step 5: Lemmatization (preferred over stemming)
        if self.config['apply_lemmatization']:
            tokens = self.lemmatize(tokens)
        
        # Step 6: Stemming (if requested instead of lemmatization)
        if self.config['apply_stemming'] and not self.config['apply_lemmatization']:
            tokens = self.stem(tokens)
        
        result = {
            'original_text': text,
            'tokens': tokens,
            'processed_text': ' '.join(tokens)
        }
        
        if use_cache:
            self.processed_docs_cache[cache_key] = result
            
        return result
    
    def preprocess_document(self, doc):
        """Preprocess a single document"""
        result = self.preprocess(doc['text'])
        return {
            'doc_id': doc['doc_id'],
            'original_text': doc['text'],
            'processed_text': result['processed_text'],
            'tokens': result['tokens']
        }
    
    def preprocess_query(self, query_text):
        """Preprocess a query"""
        return self.preprocess(query_text)
    
    def batch_preprocess(self, documents, save_path=None):
        """Preprocess a batch of documents"""
        processed = []
        total = len(documents)
        
        for i, doc in enumerate(documents):
            processed_doc = self.preprocess_document(doc)
            processed.append(processed_doc)
            
            if (i + 1) % 1000 == 0:
                print(f"  Processed {i+1}/{total} documents...")
        
        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(processed, f)
            print(f"Saved preprocessed documents to {save_path}")
        
        return processed
    
    def get_stats(self):
        """Get preprocessing statistics"""
        return {
            'cache_size': len(self.processed_docs_cache),
            'config': self.config
        }
