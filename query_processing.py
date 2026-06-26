"""
Task 4: Query Processing Service
Handles query parsing, validation, expansion, and preprocessing
"""
import re
from collections import Counter
import pickle


class QueryProcessingService:
    """
    Service for processing search queries
    Features:
    - Query parsing and tokenization
    - Query validation
    - Query expansion (synonyms, related terms)
    - Boolean query support
    - Phrase query support
    """
    
    def __init__(self, preprocessing_service=None):
        self.preprocessing_service = preprocessing_service
        self.query_history = []
        self.query_stats = {
            'total_queries': 0,
            'avg_query_length': 0,
            'common_terms': []
        }
        self.expansion_cache = {}
    
    def parse_query(self, query_text):
        """
        Parse query text into structured components
        Supports:
        - Boolean operators (AND, OR, NOT)
        - Phrases in quotes
        - Parentheses for grouping
        """
        result = {
            'original': query_text,
            'type': 'simple',  # simple, boolean, phrase
            'terms': [],
            'phrases': [],
            'boolean_operators': [],
            'negations': []
        }
        
        # Detect boolean operators
        if any(op in query_text.upper() for op in ['AND', 'OR', 'NOT']):
            result['type'] = 'boolean'
            result['boolean_operators'] = re.findall(r'\b(AND|OR|NOT)\b', query_text.upper())
        
        # Extract phrases (quoted text)
        phrases = re.findall(r'"([^"]*)"', query_text)
        if phrases:
            result['phrases'] = phrases
            result['type'] = 'phrase'
        
        return result
    
    def validate_query(self, query_text):
        """Validate query and return status"""
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'query_length': len(query_text.strip()),
            'token_count': 0
        }
        
        # Check empty query
        if not query_text or not query_text.strip():
            validation['is_valid'] = False
            validation['errors'].append('Query cannot be empty')
            return validation
        
        # Check minimum length
        if len(query_text.strip()) < 2:
            validation['warnings'].append('Query is very short')
        
        # Check for special characters
        if re.search(r'[^\w\s\-"\'\.\,]', query_text):
            validation['warnings'].append('Query contains special characters')
        
        # Count tokens after preprocessing
        if self.preprocessing_service:
            processed = self.preprocessing_service.preprocess_query(query_text)
            validation['token_count'] = len(processed['tokens'])
            
            if validation['token_count'] == 0:
                validation['is_valid'] = False
                validation['errors'].append('Query contains only stopwords or invalid tokens')
        
        return validation
    
    def expand_query(self, query_tokens, method='synonyms'):
        """
        Expand query with related terms
        Methods: synonyms, wordnet, co_occurrence
        """
        cache_key = (tuple(query_tokens), method)
        if cache_key in self.expansion_cache:
            return self.expansion_cache[cache_key]
        
        expanded = set(query_tokens)
        
        if method == 'synonyms':
            # Simple synonym expansion using WordNet
            try:
                from nltk.corpus import wordnet
                for token in query_tokens:
                    synsets = wordnet.synsets(token)
                    for syn in synsets[:2]:  # Limit to first 2 synsets
                        for lemma in syn.lemmas()[:2]:
                            synonym = lemma.name().replace('_', ' ')
                            if synonym != token:
                                expanded.add(synonym)
            except:
                pass
        
        elif method == 'morphological':
            # Add morphological variations
            import nltk
            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            
            for token in query_tokens:
                # Add lemmatized form
                lemma = lemmatizer.lemmatize(token)
                expanded.add(lemma)
                
                # Add stemmed form (Porter)
                from nltk.stem import PorterStemmer
                stemmer = PorterStemmer()
                stem = stemmer.stem(token)
                expanded.add(stem)
        
        result = list(expanded)
        self.expansion_cache[cache_key] = result
        return result
    
    def process_query(self, query_text, expand=False, expansion_method='synonyms'):
        """
        Full query processing pipeline
        Returns processed query ready for matching
        """
        # Step 1: Parse
        parsed = self.parse_query(query_text)
        
        # Step 2: Validate
        validation = self.validate_query(query_text)
        
        if not validation['is_valid']:
            return {
                'success': False,
                'errors': validation['errors'],
                'parsed': parsed,
                'validation': validation
            }
        
        # Step 3: Preprocess
        if self.preprocessing_service:
            processed = self.preprocessing_service.preprocess_query(query_text)
            tokens = processed['tokens']
        else:
            tokens = query_text.lower().split()
        
        # Step 4: Expand if requested
        expanded_tokens = tokens
        if expand:
            expanded_tokens = self.expand_query(tokens, expansion_method)
        
        # Update stats
        self.query_history.append({
            'query': query_text,
            'tokens': tokens
        })
        self.query_stats['total_queries'] += 1
        
        return {
            'success': True,
            'parsed': parsed,
            'validation': validation,
            'tokens': tokens,
            'expanded_tokens': expanded_tokens,
            'processed_text': ' '.join(tokens),
            'query_type': parsed['type']
        }
    
    def get_suggestions(self, partial_query, top_k=5):
        """
        Get query suggestions based on history
        """
        if not partial_query or len(partial_query) < 2:
            return []
        
        partial_lower = partial_query.lower()
        suggestions = []
        
        # Simple matching from history
        for entry in self.query_history:
            if entry['query'].lower().startswith(partial_lower):
                suggestions.append(entry['query'])
        
        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        
        return unique[:top_k]
    
    def get_stats(self):
        """Get query processing statistics"""
        if self.query_history:
            avg_len = sum(len(q['tokens']) for q in self.query_history) / len(self.query_history)
            self.query_stats['avg_query_length'] = avg_len
            
            # Get common terms
            all_terms = []
            for q in self.query_history:
                all_terms.extend(q['tokens'])
            self.query_stats['common_terms'] = Counter(all_terms).most_common(10)
        
        return self.query_stats
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'query_history': self.query_history,
                'query_stats': self.query_stats,
                'expansion_cache': self.expansion_cache
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.query_history = data['query_history']
        self.query_stats = data['query_stats']
        self.expansion_cache = data['expansion_cache']
