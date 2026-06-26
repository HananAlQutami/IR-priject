"""
Task 7: Query Refinement Service
Implements query expansion, reformulation, and suggestion techniques
"""
import pickle
from collections import defaultdict, Counter
import numpy as np
import re


class QueryRefinementService:
    """
    Service for refining and improving queries
    Features:
    - Query expansion (pseudo-relevance feedback, WordNet)
    - Query suggestion (autocomplete, related queries)
    - Query reformulation (spelling correction)
    - Rocchio feedback
    """
    
    def __init__(self, indexing_service=None, preprocessing_service=None):
        self.indexing_service = indexing_service
        self.preprocessing_service = preprocessing_service
        
        # Query logs for learning
        self.query_logs = []
        
        # Term co-occurrence matrix for expansion
        self.term_cooccurrence = defaultdict(lambda: defaultdict(int))
        
        # Vocabulary
        self.vocabulary = set()
        
        # Query suggestions cache
        self.suggestions_cache = {}
    
    def pseudo_relevance_feedback(self, query_tokens, top_docs=5, expansion_terms=10):
        """
        Pseudo-Relevance Feedback using Rocchio algorithm
        Expand query based on top-ranked documents
        """
        if not self.indexing_service:
            return query_tokens
        
        # Get candidate documents containing query terms
        candidates = set()
        for term in query_tokens:
            candidates.update(self.indexing_service.get_postings(term))
        
        if not candidates:
            return query_tokens
        
        # Score candidates with simple TF sum
        doc_scores = {}
        for doc_id in candidates:
            score = sum(self.indexing_service.get_term_frequency(term, doc_id) 
                       for term in query_tokens)
            doc_scores[doc_id] = score
        
        # Get top documents
        top_doc_ids = sorted(doc_scores.keys(), 
                           key=lambda d: doc_scores[d], 
                           reverse=True)[:top_docs]
        
        # Extract expansion terms from top documents
        term_scores = defaultdict(float)
        for doc_id in top_doc_ids:
            for term in self.indexing_service.vocabulary:
                if term in query_tokens:
                    continue
                tf = self.indexing_service.get_term_frequency(term, doc_id)
                df = self.indexing_service.get_document_frequency(term)
                if tf > 0 and df > 0:
                    # TF-IDF weighting
                    idf = np.log(self.indexing_service.total_docs / df)
                    term_scores[term] += tf * idf
        
        # Select top expansion terms
        expansion = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)[:expansion_terms]
        expansion_tokens = [term for term, _ in expansion]
        
        # Combine original query with expansion
        expanded_query = query_tokens + expansion_tokens
        
        return expanded_query
    
    def rocchio_feedback(self, query_tokens, relevant_docs, irrelevant_docs=None, 
                        alpha=1.0, beta=0.75, gamma=0.15):
        """
        Rocchio Relevance Feedback
        
        Args:
            query_tokens: Original query tokens
            relevant_docs: List of relevant document IDs
            irrelevant_docs: List of irrelevant document IDs
            alpha: Weight for original query
            beta: Weight for relevant documents
            gamma: Weight for irrelevant documents
        """
        if not self.indexing_service:
            return query_tokens
        
        # Build query vector
        query_vector = defaultdict(float)
        for token in query_tokens:
            query_vector[token] = alpha * 1.0  # Binary query weight
        
        # Add relevant document centroids
        if relevant_docs:
            for doc_id in relevant_docs:
                for term in self.indexing_service.vocabulary:
                    tf = self.indexing_service.get_term_frequency(term, doc_id)
                    if tf > 0:
                        df = self.indexing_service.get_document_frequency(term)
                        idf = np.log(self.indexing_service.total_docs / (df + 1))
                        query_vector[term] += (beta / len(relevant_docs)) * tf * idf
        
        # Subtract irrelevant document centroids
        if irrelevant_docs:
            for doc_id in irrelevant_docs:
                for term in self.indexing_service.vocabulary:
                    tf = self.indexing_service.get_term_frequency(term, doc_id)
                    if tf > 0:
                        df = self.indexing_service.get_document_frequency(term)
                        idf = np.log(self.indexing_service.total_docs / (df + 1))
                        query_vector[term] -= (gamma / len(irrelevant_docs)) * tf * idf
        
        # Select top terms as expanded query
        sorted_terms = sorted(query_vector.items(), key=lambda x: x[1], reverse=True)
        
        # Keep original terms plus top new terms
        original_set = set(query_tokens)
        expanded = list(query_tokens)
        
        for term, score in sorted_terms:
            if term not in original_set and score > 0:
                expanded.append(term)
            if len(expanded) >= len(query_tokens) + 10:  # Limit expansion
                break
        
        return expanded
    
    def wordnet_expansion(self, query_tokens, max_synonyms=2):
        """Expand query using WordNet synonyms"""
        try:
            from nltk.corpus import wordnet
            
            expanded = list(query_tokens)
            for token in query_tokens:
                synonyms = set()
                for syn in wordnet.synsets(token)[:2]:
                    for lemma in syn.lemmas()[:max_synonyms]:
                        syn_word = lemma.name().replace('_', ' ').lower()
                        if syn_word != token:
                            synonyms.add(syn_word)
                expanded.extend(list(synonyms))
            
            return expanded
        except:
            return query_tokens
    
    def suggest_queries(self, partial_query, top_k=5):
        """
        Suggest queries based on partial input
        Uses query history and index terms
        """
        if not partial_query or len(partial_query) < 2:
            return []
        
        cache_key = partial_query.lower()
        if cache_key in self.suggestions_cache:
            return self.suggestions_cache[cache_key]
        
        suggestions = []
        partial_lower = partial_query.lower()
        
        # Match from query history
        for log_entry in self.query_logs:
            query_text = log_entry.get('query', '')
            if query_text.lower().startswith(partial_lower):
                suggestions.append(query_text)
        
        # Match from vocabulary (index terms)
        if self.indexing_service:
            for term in self.indexing_service.vocabulary:
                if term.startswith(partial_lower) and len(term) > len(partial_lower):
                    suggestions.append(term)
        
        # Remove duplicates and sort by frequency
        seen = set()
        unique = []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        
        suggestions = unique[:top_k]
        self.suggestions_cache[cache_key] = suggestions
        
        return suggestions
    
    def correct_spelling(self, query_tokens):
        """Simple spelling correction using edit distance"""
        if not self.indexing_service or not self.indexing_service.vocabulary:
            return query_tokens
        
        corrected = []
        vocab_list = list(self.indexing_service.vocabulary)
        
        for token in query_tokens:
            if token in self.indexing_service.vocabulary:
                corrected.append(token)
            else:
                # Find closest word by edit distance
                min_dist = float('inf')
                closest = token
                
                for vocab_word in vocab_list:
                    dist = self._edit_distance(token, vocab_word)
                    if dist < min_dist:
                        min_dist = dist
                        closest = vocab_word
                
                # Only correct if distance is small
                if min_dist <= 2:
                    corrected.append(closest)
                else:
                    corrected.append(token)
        
        return corrected
    
    def _edit_distance(self, s1, s2):
        """Calculate Levenshtein edit distance"""
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        return dp[m][n]
    
    def refine_query(self, query_tokens, method='prf', **kwargs):
        """
        Main refinement function
        
        Args:
            query_tokens: Original query tokens
            method: 'prf', 'rocchio', 'wordnet', 'spelling'
            **kwargs: Additional arguments for specific methods
        """
        if method == 'prf':
            return self.pseudo_relevance_feedback(query_tokens, **kwargs)
        elif method == 'rocchio':
            return self.rocchio_feedback(query_tokens, **kwargs)
        elif method == 'wordnet':
            return self.wordnet_expansion(query_tokens, **kwargs)
        elif method == 'spelling':
            return self.correct_spelling(query_tokens)
        else:
            return query_tokens
    
    def log_query(self, query_text, results_count, user_feedback=None):
        """Log query for learning"""
        self.query_logs.append({
            'query': query_text,
            'results_count': results_count,
            'feedback': user_feedback
        })
    
    def get_stats(self):
        """Get refinement statistics"""
        return {
            'total_queries_logged': len(self.query_logs),
            'vocabulary_size': len(self.vocabulary) if self.indexing_service else 0,
            'cache_size': len(self.suggestions_cache)
        }
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'query_logs': self.query_logs,
                'suggestions_cache': self.suggestions_cache,
                'term_cooccurrence': dict(self.term_cooccurrence)
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.query_logs = data['query_logs']
        self.suggestions_cache = data['suggestions_cache']
        self.term_cooccurrence = defaultdict(lambda: defaultdict(int), data['term_cooccurrence'])
