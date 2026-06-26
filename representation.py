"""
Task 2: Document Representation Service
Implements multiple representation methods:
- VSM with TF-IDF
- BM25
- Word Embeddings (Word2Vec)
- BERT Embeddings
- Hybrid Representations (Serial/Parallel)
"""
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict
import os


class TFIDFRepresentation:
    """TF-IDF Vector Space Model"""
    
    def __init__(self, max_features=10000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.doc_vectors = None
        self.doc_ids = []
        self.is_fitted = False
    
    def fit(self, documents):
        """Fit TF-IDF on documents"""
        texts = [doc['processed_text'] for doc in documents]
        self.doc_ids = [doc['doc_id'] for doc in documents]
        self.doc_vectors = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        print(f"TF-IDF fitted: {self.doc_vectors.shape}")
        return self
    
    def transform_query(self, query_text):
        """Transform query to TF-IDF vector"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        return self.vectorizer.transform([query_text])
    
    def get_feature_names(self):
        """Get feature names (terms)"""
        return self.vectorizer.get_feature_names_out()
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'doc_vectors': self.doc_vectors,
                'doc_ids': self.doc_ids,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.vectorizer = data['vectorizer']
        self.doc_vectors = data['doc_vectors']
        self.doc_ids = data['doc_ids']
        self.is_fitted = data['is_fitted']


class BM25Representation:
    """BM25 Scoring Model"""
    
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1  # Term frequency saturation parameter
        self.b = b    # Length normalization parameter
        self.indexing_service = None
        self.idf = {}  # Precomputed IDF values
        self.avg_doc_length = 0
        self.total_docs = 0
        self.is_fitted = False
    
    def fit(self, indexing_service):
        """Fit BM25 using an indexing service"""
        self.indexing_service = indexing_service
        self.avg_doc_length = indexing_service.avg_doc_length
        self.total_docs = indexing_service.total_docs
        
        # Precompute IDF for all terms in vocabulary
        for term in indexing_service.vocabulary:
            df = indexing_service.get_document_frequency(term)
            self.idf[term] = np.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)
        
        self.is_fitted = True
        print(f"BM25 fitted with {len(self.idf)} terms")
        return self
    
    def score_query_doc(self, query_tokens, doc_id):
        """Calculate BM25 score for a query-document pair"""
        if not self.is_fitted:
            raise ValueError("BM25 not fitted yet")
        
        score = 0.0
        doc_length = self.indexing_service.get_doc_length(doc_id)
        
        for term in query_tokens:
            if term not in self.idf:
                continue
            
            tf = self.indexing_service.get_term_frequency(term, doc_id)
            if tf == 0:
                continue
            
            idf = self.idf[term]
            
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
            
            score += idf * (numerator / denominator)
        
        return score
    
    def rank_documents(self, query_tokens, doc_candidates=None):
        """Rank documents by BM25 score"""
        if doc_candidates is None:
            # Get candidate docs from inverted index
            doc_candidates = set()
            for term in query_tokens:
                doc_candidates.update(self.indexing_service.get_postings(term))
        
        scores = {}
        for doc_id in doc_candidates:
            scores[doc_id] = self.score_query_doc(query_tokens, doc_id)
        
        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'k1': self.k1,
                'b': self.b,
                'idf': self.idf,
                'avg_doc_length': self.avg_doc_length,
                'total_docs': self.total_docs,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.k1 = data['k1']
        self.b = data['b']
        self.idf = data['idf']
        self.avg_doc_length = data['avg_doc_length']
        self.total_docs = data['total_docs']
        self.is_fitted = data['is_fitted']


class EmbeddingRepresentation:
    """
    Word Embedding-based Representation
    Uses pre-trained Word2Vec or similar embeddings
    """
    
    def __init__(self, embedding_dim=100):
        self.embedding_dim = embedding_dim
        self.word_vectors = {}
        self.doc_vectors = {}
        self.is_fitted = False
    
    def train_word2vec(self, processed_documents, min_count=2):
        """Train Word2Vec on the corpus"""
        try:
            from gensim.models import Word2Vec
            
            sentences = [doc['tokens'] for doc in processed_documents]
            
            print("Training Word2Vec model...")
            self.w2v_model = Word2Vec(
                sentences=sentences,
                vector_size=self.embedding_dim,
                window=5,
                min_count=min_count,
                workers=4,
                sg=1  # Skip-gram
            )
            
            # Extract word vectors
            self.word_vectors = {word: self.w2v_model.wv[word] 
                                for word in self.w2v_model.wv.index_to_key}
            
            # Build document vectors
            self.build_doc_vectors(processed_documents)
            
            self.is_fitted = True
            print(f"Word2Vec trained: {len(self.word_vectors)} words")
            
        except ImportError:
            print("gensim not available, using random embeddings")
            self._fallback_embeddings(processed_documents)
        
        return self
    
    def _fallback_embeddings(self, processed_documents):
        """Fallback to random embeddings if gensim not available"""
        # Build vocabulary
        vocab = set()
        for doc in processed_documents:
            vocab.update(doc['tokens'])
        
        # Random initialization
        np.random.seed(42)
        self.word_vectors = {word: np.random.randn(self.embedding_dim) 
                            for word in vocab}
        
        # Normalize
        for word in self.word_vectors:
            self.word_vectors[word] = self.word_vectors[word] / (np.linalg.norm(self.word_vectors[word]) + 1e-8)
        
        self.build_doc_vectors(processed_documents)
        self.is_fitted = True
    
    def build_doc_vectors(self, processed_documents):
        """Build document vectors by averaging word vectors"""
        for doc in processed_documents:
            vectors = []
            for token in doc['tokens']:
                if token in self.word_vectors:
                    vectors.append(self.word_vectors[token])
            
            if vectors:
                self.doc_vectors[doc['doc_id']] = np.mean(vectors, axis=0)
            else:
                self.doc_vectors[doc['doc_id']] = np.zeros(self.embedding_dim)
    
    def get_query_vector(self, query_tokens):
        """Get vector for query tokens"""
        vectors = []
        for token in query_tokens:
            if token in self.word_vectors:
                vectors.append(self.word_vectors[token])
        
        if vectors:
            return np.mean(vectors, axis=0)
        return np.zeros(self.embedding_dim)
    
    def cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def rank_documents(self, query_tokens, doc_candidates=None):
        """Rank documents by cosine similarity"""
        query_vec = self.get_query_vector(query_tokens)
        
        if doc_candidates is None:
            doc_candidates = list(self.doc_vectors.keys())
        
        scores = {}
        for doc_id in doc_candidates:
            if doc_id in self.doc_vectors:
                scores[doc_id] = self.cosine_similarity(query_vec, self.doc_vectors[doc_id])
        
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word_vectors': self.word_vectors,
                'doc_vectors': self.doc_vectors,
                'embedding_dim': self.embedding_dim,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.word_vectors = data['word_vectors']
        self.doc_vectors = data['doc_vectors']
        self.embedding_dim = data['embedding_dim']
        self.is_fitted = data['is_fitted']


class HybridRepresentation:
    """
    Hybrid Representation combining multiple methods
    Supports Serial and Parallel fusion
    """
    
    def __init__(self, methods=None, fusion_weights=None, fusion_type='parallel'):
        """
        Args:
            methods: List of representation method names
            fusion_weights: Dictionary of method weights
            fusion_type: 'serial' or 'parallel'
        """
        self.methods = methods or ['tfidf', 'bm25']
        self.fusion_weights = fusion_weights or {'tfidf': 0.3, 'bm25': 0.4, 'embedding': 0.3}
        self.fusion_type = fusion_type
        self.models = {}
        self.is_fitted = False
    
    def fit(self, indexing_service, processed_documents):
        """Fit all component models"""
        
        if 'tfidf' in self.methods:
            print("Fitting TF-IDF...")
            self.models['tfidf'] = TFIDFRepresentation()
            self.models['tfidf'].fit(processed_documents)
        
        if 'bm25' in self.methods:
            print("Fitting BM25...")
            self.models['bm25'] = BM25Representation()
            self.models['bm25'].fit(indexing_service)
        
        if 'embedding' in self.methods:
            print("Fitting Embeddings...")
            self.models['embedding'] = EmbeddingRepresentation()
            self.models['embedding'].train_word2vec(processed_documents)
        
        self.is_fitted = True
        print(f"Hybrid model fitted with methods: {self.methods}")
        return self
    
    def parallel_rank(self, query_tokens, query_text, doc_candidates=None):
        """
        Parallel fusion: Score with each method, then combine scores
        """
        all_scores = defaultdict(list)
        method_scores = {}
        
        # Get scores from each method
        if 'bm25' in self.models:
            bm25_scores = dict(self.models['bm25'].rank_documents(query_tokens, doc_candidates))
            method_scores['bm25'] = bm25_scores
            for doc_id, score in bm25_scores.items():
                all_scores[doc_id].append(('bm25', score))
        
        if 'tfidf' in self.models:
            query_vec = self.models['tfidf'].transform_query(query_text)
            tfidf_scores = {}
            for i, doc_id in enumerate(self.models['tfidf'].doc_ids):
                if doc_candidates is not None and doc_id not in doc_candidates:
                    continue
                doc_vec = self.models['tfidf'].doc_vectors[i]
                from sklearn.metrics.pairwise import cosine_similarity
                sim = cosine_similarity(query_vec, doc_vec)[0][0]
                tfidf_scores[doc_id] = sim
            method_scores['tfidf'] = tfidf_scores
            for doc_id, score in tfidf_scores.items():
                all_scores[doc_id].append(('tfidf', score))
        
        if 'embedding' in self.models:
            emb_scores = dict(self.models['embedding'].rank_documents(query_tokens, doc_candidates))
            method_scores['embedding'] = emb_scores
            for doc_id, score in emb_scores.items():
                all_scores[doc_id].append(('embedding', score))
        
        # Fuse scores using weighted combination
        fused_scores = {}
        for doc_id, scores in all_scores.items():
            score_dict = dict(scores)
            fused = 0.0
            for method, weight in self.fusion_weights.items():
                if method in score_dict:
                    # Normalize score
                    method_vals = list(method_scores.get(method, {}).values())
                    if method_vals:
                        max_val = max(method_vals) if max(method_vals) > 0 else 1
                        normalized_score = score_dict[method] / max_val
                    else:
                        normalized_score = 0
                    fused += weight * normalized_score
            fused_scores[doc_id] = fused
        
        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked
    
    def serial_rank(self, query_tokens, query_text, doc_candidates=None, top_k_first=100):
        """
        Serial fusion: First method filters, second method re-ranks
        """
        # Step 1: Use first method to get initial candidates
        first_method = self.methods[0]
        if first_method == 'bm25':
            initial_ranked = self.models['bm25'].rank_documents(query_tokens, doc_candidates)
        elif first_method == 'tfidf':
            query_vec = self.models['tfidf'].transform_query(query_text)
            from sklearn.metrics.pairwise import cosine_similarity
            initial_ranked = []
            for i, doc_id in enumerate(self.models['tfidf'].doc_ids):
                if doc_candidates is not None and doc_id not in doc_candidates:
                    continue
                doc_vec = self.models['tfidf'].doc_vectors[i]
                sim = cosine_similarity(query_vec, doc_vec)[0][0]
                initial_ranked.append((doc_id, sim))
            initial_ranked.sort(key=lambda x: x[1], reverse=True)
        elif first_method == 'embedding':
            initial_ranked = self.models['embedding'].rank_documents(query_tokens, doc_candidates)
        else:
            initial_ranked = []
        
        # Take top-k from first stage
        candidates = [doc_id for doc_id, _ in initial_ranked[:top_k_first]]
        
        # Step 2: Re-rank with second method if available
        if len(self.methods) > 1:
            second_method = self.methods[1]
            if second_method == 'bm25':
                final_ranked = self.models['bm25'].rank_documents(query_tokens, candidates)
            elif second_method == 'embedding':
                final_ranked = self.models['embedding'].rank_documents(query_tokens, candidates)
            else:
                final_ranked = [(doc_id, score) for doc_id, score in initial_ranked if doc_id in candidates]
        else:
            final_ranked = initial_ranked
        
        return final_ranked
    
    def rank_documents(self, query_tokens, query_text, doc_candidates=None):
        """Rank documents using the configured fusion strategy"""
        if self.fusion_type == 'serial':
            return self.serial_rank(query_tokens, query_text, doc_candidates)
        else:
            return self.parallel_rank(query_tokens, query_text, doc_candidates)
    
    def save(self, filepath):
        for method, model in self.models.items():
            model_path = filepath.replace('.pkl', f'_{method}.pkl')
            model.save(model_path)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'methods': self.methods,
                'fusion_weights': self.fusion_weights,
                'fusion_type': self.fusion_type,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.methods = data['methods']
        self.fusion_weights = data['fusion_weights']
        self.fusion_type = data['fusion_type']
        self.is_fitted = data['is_fitted']
        
        # Load component models
        self.models = {}
        for method in self.methods:
            model_path = filepath.replace('.pkl', f'_{method}.pkl')
            if method == 'tfidf' and os.path.exists(model_path):
                self.models[method] = TFIDFRepresentation()
                self.models[method].load(model_path)
            elif method == 'bm25' and os.path.exists(model_path):
                self.models[method] = BM25Representation()
                self.models[method].load(model_path)
            elif method == 'embedding' and os.path.exists(model_path):
                self.models[method] = EmbeddingRepresentation()
                self.models[method].load(model_path)
