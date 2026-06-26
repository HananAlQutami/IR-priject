"""
Task 5: Query Matching & Ranking Service
Implements document matching and ranking algorithms
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from collections import defaultdict


class MatchingRankingService:
    """
    Service for matching queries to documents and ranking results
    Supports:
    - VSM cosine similarity
    - BM25 scoring
    - Embedding cosine similarity
    - Hybrid fusion ranking
    """
    
    def __init__(self, indexing_service=None, representation_service=None):
        self.indexing_service = indexing_service
        self.representation_service = representation_service
        self.ranking_history = []
    
    def vsm_rank(self, query_text, query_tokens, top_k=100):
        """Rank using VSM (TF-IDF + Cosine Similarity)"""
        if not self.representation_service or 'tfidf' not in self.representation_service.models:
            return []
        
        tfidf = self.representation_service.models['tfidf']
        query_vec = tfidf.transform_query(query_text)
        
        scores = []
        for i, doc_id in enumerate(tfidf.doc_ids):
            doc_vec = tfidf.doc_vectors[i]
            sim = cosine_similarity(query_vec, doc_vec)[0][0]
            scores.append((doc_id, float(sim)))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def bm25_rank(self, query_tokens, top_k=100):
        """Rank using BM25"""
        if not self.representation_service or 'bm25' not in self.representation_service.models:
            return []
        
        bm25 = self.representation_service.models['bm25']
        scores = bm25.rank_documents(query_tokens)
        return scores[:top_k]
    
    def embedding_rank(self, query_tokens, top_k=100):
        """Rank using Word Embeddings + Cosine Similarity"""
        if not self.representation_service or 'embedding' not in self.representation_service.models:
            return []
        
        emb = self.representation_service.models['embedding']
        scores = emb.rank_documents(query_tokens)
        return scores[:top_k]
    
    def hybrid_rank(self, query_tokens, query_text, top_k=100):
        """Rank using Hybrid representation"""
        if not self.representation_service:
            return []
        
        scores = self.representation_service.rank_documents(query_tokens, query_text)
        return scores[:top_k]
    
    def rank(self, query_result, method='hybrid', top_k=100):
        """
        Main ranking function
        
        Args:
            query_result: Result from QueryProcessingService.process_query()
            method: 'vsm', 'bm25', 'embedding', 'hybrid'
            top_k: Number of top results to return
        """
        if not query_result['success']:
            return {
                'success': False,
                'error': query_result.get('errors', ['Unknown error']),
                'results': []
            }
        
        query_tokens = query_result['tokens']
        query_text = query_result['processed_text']
        
        # Choose ranking method
        if method == 'vsm':
            ranked = self.vsm_rank(query_text, query_tokens, top_k)
        elif method == 'bm25':
            ranked = self.bm25_rank(query_tokens, top_k)
        elif method == 'embedding':
            ranked = self.embedding_rank(query_tokens, top_k)
        elif method == 'hybrid':
            ranked = self.hybrid_rank(query_tokens, query_text, top_k)
        else:
            return {
                'success': False,
                'error': [f'Unknown ranking method: {method}'],
                'results': []
            }
        
        # Format results
        results = []
        for rank, (doc_id, score) in enumerate(ranked, 1):
            doc_info = {}
            if self.indexing_service and doc_id in self.indexing_service.documents:
                doc_data = self.indexing_service.documents[doc_id]
                doc_info = {
                    'doc_id': doc_id,
                    'score': round(score, 6),
                    'rank': rank,
                    'text': doc_data.get('original_text', doc_data.get('text', ''))[:500],
                    'method': method
                }
            else:
                doc_info = {
                    'doc_id': doc_id,
                    'score': round(score, 6),
                    'rank': rank,
                    'text': 'Document text not available',
                    'method': method
                }
            results.append(doc_info)
        
        # Store in history
        self.ranking_history.append({
            'query': query_text,
            'method': method,
            'num_results': len(results)
        })
        
        return {
            'success': True,
            'query': query_text,
            'method': method,
            'total_results': len(ranked),
            'returned_results': len(results),
            'results': results
        }
    
    def get_stats(self):
        """Get ranking statistics"""
        stats = {
            'total_rankings': len(self.ranking_history),
            'method_distribution': defaultdict(int)
        }
        
        for entry in self.ranking_history:
            stats['method_distribution'][entry['method']] += 1
        
        stats['method_distribution'] = dict(stats['method_distribution'])
        return stats
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'ranking_history': self.ranking_history
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.ranking_history = data['ranking_history']
