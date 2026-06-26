"""
Task 6: SOA Architecture - API Gateway
Implements Service Oriented Architecture with REST API
Services: Preprocessing, Indexing, Representation, Query Processing, 
          Matching & Ranking, Query Refinement, Evaluation
"""
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import PreprocessingService
from indexing import IndexingService
from representation import HybridRepresentation
from query_processing import QueryProcessingService
from matching_ranking import MatchingRankingService
from query_refinement import QueryRefinementService
from evaluation import EvaluationService
from web_crawler import WebCrawlerService
import time


class IRSystemAPI:
    """
    API Gateway for Information Retrieval System
    Implements SOA with the following services:
    - Preprocessing Service
    - Indexing Service  
    - Representation Service
    - Query Processing Service
    - Matching & Ranking Service
    - Query Refinement Service
    - Evaluation Service
    """
    
    def __init__(self, data_dir='./data', models_dir='./models'):
        self.data_dir = data_dir
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        
        # Initialize services
        print("Initializing IR System Services...")
        
        self.preprocessing_service = PreprocessingService()
        self.indexing_service = IndexingService()
        self.representation_service = HybridRepresentation()
        self.query_processing_service = QueryProcessingService(self.preprocessing_service)
        self.matching_ranking_service = MatchingRankingService()
        self.query_refinement_service = QueryRefinementService()
        self.evaluation_service = None  # Initialized after loading qrels
        self.web_crawler_service = WebCrawlerService()
        
        # System state
        self.is_initialized = False
        self.documents = []
        self.queries = []
        self.qrels = []
    
    def initialize_system(self, sample_size=None):
        """Initialize the IR system with data"""
        print("\n=== Initializing IR System ===")
        
        # Load documents
        print("Loading documents...")
        with open(os.path.join(self.data_dir, 'documents.pkl'), 'rb') as f:
            all_docs = pickle.load(f)
        
        if sample_size:
            self.documents = all_docs[:sample_size]
        else:
            self.documents = all_docs
        
        print(f"Loaded {len(self.documents)} documents")
        
        # Load queries
        print("Loading queries...")
        with open(os.path.join(self.data_dir, 'queries.pkl'), 'rb') as f:
            self.queries = pickle.load(f)
        print(f"Loaded {len(self.queries)} queries")
        
        # Load qrels
        print("Loading qrels...")
        with open(os.path.join(self.data_dir, 'qrels.pkl'), 'rb') as f:
            self.qrels = pickle.load(f)
        print(f"Loaded {len(self.qrels)} qrels")
        
        # Initialize evaluation service
        self.evaluation_service = EvaluationService(self.qrels)
        self.query_refinement_service.indexing_service = self.indexing_service
        
        # Step 1: Preprocess documents
        print("\n[Task 1] Preprocessing documents...")
        processed_docs = self.preprocessing_service.batch_preprocess(self.documents)
        
        # Save preprocessed docs
        with open(os.path.join(self.models_dir, 'processed_docs.pkl'), 'wb') as f:
            pickle.dump(processed_docs, f)
        
        # Step 2: Build inverted index
        print("\n[Task 3] Building inverted index...")
        self.indexing_service.build_index(processed_docs)
        self.indexing_service.save(os.path.join(self.models_dir, 'index.pkl'))
        
        # Step 3: Build representation models
        print("\n[Task 2] Building representation models...")
        self.representation_service.fit(self.indexing_service, processed_docs)
        self.representation_service.save(os.path.join(self.models_dir, 'hybrid_repr.pkl'))
        
        # Step 4: Initialize matching service
        print("\n[Task 5] Initializing matching & ranking service...")
        self.matching_ranking_service.indexing_service = self.indexing_service
        self.matching_ranking_service.representation_service = self.representation_service
        
        self.is_initialized = True
        print("\n=== IR System Initialized Successfully ===")
        
        return {
            'status': 'success',
            'num_documents': len(self.documents),
            'num_queries': len(self.queries),
            'num_qrels': len(self.qrels),
            'index_stats': self.indexing_service.get_stats()
        }
    
    def search(self, query_text, method='hybrid', top_k=10, refine=False):
        """Main search endpoint"""
        if not self.is_initialized:
            return {'error': 'System not initialized'}, 500
        
        # Process query (Task 4)
        query_result = self.query_processing_service.process_query(query_text)
        
        if not query_result['success']:
            return {'error': query_result['errors']}, 400
        
        # Refine query if requested (Task 7)
        if refine:
            expanded_tokens = self.query_refinement_service.refine_query(
                query_result['tokens'], method='prf'
            )
            query_result['tokens'] = expanded_tokens
            query_result['processed_text'] = ' '.join(expanded_tokens)
        
        # Rank documents (Task 5)
        ranking_result = self.matching_ranking_service.rank(query_result, method, top_k)
        
        return ranking_result
    
    def evaluate(self, method='hybrid', num_queries=None):
        """Evaluate system performance (Task 8)"""
        if not self.is_initialized:
            return {'error': 'System not initialized'}, 500
        
        if not self.evaluation_service:
            return {'error': 'Evaluation service not initialized'}, 500
        
        # Run queries and collect results
        queries_to_eval = self.queries[:num_queries] if num_queries else self.queries
        results_dict = {}
        
        print(f"Evaluating {len(queries_to_eval)} queries with method: {method}")
        
        for i, q in enumerate(queries_to_eval):
            query_id = str(q['query_id'])
            query_text = q['text']
            
            # Search
            result = self.search(query_text, method=method, top_k=100)
            
            if result.get('success'):
                doc_ids = [r['doc_id'] for r in result['results']]
                results_dict[query_id] = doc_ids
            
            if (i + 1) % 100 == 0:
                print(f"  Evaluated {i+1} queries...")
        
        # Calculate metrics
        metrics = self.evaluation_service.evaluate(results_dict)
        
        return metrics
    
    def get_stats(self):
        """Get system statistics"""
        return {
            'system_initialized': self.is_initialized,
            'num_documents': len(self.documents),
            'num_queries': len(self.queries),
            'num_qrels': len(self.qrels),
            'services': {
                'preprocessing': self.preprocessing_service.get_stats() if self.preprocessing_service else None,
                'indexing': self.indexing_service.get_stats() if self.indexing_service else None,
                'query_processing': self.query_processing_service.get_stats() if self.query_processing_service else None,
                'matching_ranking': self.matching_ranking_service.get_stats() if self.matching_ranking_service else None,
                'query_refinement': self.query_refinement_service.get_stats() if self.query_refinement_service else None,
                'evaluation': self.evaluation_service.get_stats() if self.evaluation_service else None,
                'web_crawler': self.web_crawler_service.get_stats() if self.web_crawler_service else None
            }
        }


# Create Flask app
def create_app(data_dir='./data', models_dir='./models'):
    app = Flask(__name__, 
                template_folder='../templates',
                static_folder='../static')
    CORS(app)
    
    # Initialize IR System
    ir_system = IRSystemAPI(data_dir=data_dir, models_dir=models_dir)
    
    @app.route('/')
    def index():
        return render_template('index.html')
    
    @app.route('/api/init', methods=['POST'])
    def api_init():
        """Initialize the system"""
        data = request.get_json() or {}
        sample_size = data.get('sample_size')
        result = ir_system.initialize_system(sample_size=sample_size)
        return jsonify(result)
    
    @app.route('/api/search', methods=['POST'])
    def api_search():
        """Search endpoint"""
        data = request.get_json()
        query = data.get('query', '')
        method = data.get('method', 'hybrid')
        top_k = data.get('top_k', 10)
        refine = data.get('refine', False)
        
        if not query:
            return jsonify({'error': 'Query is required'}), 400
        
        result = ir_system.search(query, method=method, top_k=top_k, refine=refine)
        return jsonify(result)
    
    @app.route('/api/evaluate', methods=['POST'])
    def api_evaluate():
        """Evaluation endpoint"""
        data = request.get_json() or {}
        method = data.get('method', 'hybrid')
        num_queries = data.get('num_queries')
        
        metrics = ir_system.evaluate(method=method, num_queries=num_queries)
        return jsonify(metrics)
    
    @app.route('/api/stats', methods=['GET'])
    def api_stats():
        """Get system stats"""
        stats = ir_system.get_stats()
        return jsonify(stats)
    
    @app.route('/api/suggest', methods=['GET'])
    def api_suggest():
        """Query suggestion endpoint"""
        partial = request.args.get('q', '')
        suggestions = ir_system.query_refinement_service.suggest_queries(partial)
        return jsonify({'suggestions': suggestions})
    
    @app.route('/api/methods', methods=['GET'])
    def api_methods():
        """Get available retrieval methods"""
        return jsonify({
            'methods': [
                {'id': 'hybrid', 'name': 'Hybrid (Parallel Fusion)', 'description': 'Combines BM25, TF-IDF, and Embeddings'},
                {'id': 'bm25', 'name': 'BM25', 'description': 'Okapi BM25 probabilistic model'},
                {'id': 'vsm', 'name': 'VSM (TF-IDF)', 'description': 'Vector Space Model with TF-IDF'},
                {'id': 'embedding', 'name': 'Embeddings', 'description': 'Word2Vec embeddings with cosine similarity'}
            ]
        })

    @app.route('/api/crawl', methods=['POST'])
    def api_crawl():
        """Crawl URLs and add to index"""
        data = request.get_json()
        urls = data.get('urls', [])
        
        if not urls:
            return jsonify({'error': 'URLs are required'}), 400
        
        # 1. Crawl
        results = ir_system.web_crawler_service.batch_crawl(urls)
        
        # 2. Process and Add to Index
        added_count = 0
        for res in results:
            if res['success']:
                # Generate a unique ID for crawled doc
                doc_id = f"crawled_{int(time.time())}_{added_count}"
                
                # Preprocess
                processed = ir_system.preprocessing_service.preprocess(res['text'])
                
                # Add to index and representation models
                doc_data = {
                    'doc_id': doc_id,
                    'text': res['text'],
                    'title': res['title'],
                    'url': res['url']
                }
                
                ir_system.indexing_service.add_document(doc_id, processed['tokens'], doc_data)
                
                # Update representation models with the new document
                # Note: In a real system we might need to refit, but for now we just add to index
                added_count += 1
        
        # Update representation models if new docs were added
        if added_count > 0:
            # Re-initialize representation to include new documents
            # For simplicity in this "medium level" project, we'll just update the index
            # and rely on the fact that some models use the index directly
            ir_system.is_initialized = True 
            
        return jsonify({
            'status': 'success',
            'added_count': added_count,
            'results': results
        })

    return app


if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)
