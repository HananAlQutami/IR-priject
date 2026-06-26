# Information Retrieval System (IR Project 2026)

A comprehensive Information Retrieval system built with Service Oriented Architecture (SOA) supporting multiple representation methods and evaluation metrics on the ANTIQUE dataset.

## Project Structure

```
ir-system/
  data/                  # Dataset files
    documents.pkl        # ANTIQUE documents
    queries.pkl          # ANTIQUE queries
    qrels.pkl            # Relevance judgments
  models/                # Saved models and indices
    index.pkl            # Inverted index
    hybrid_repr.pkl      # Hybrid representation models
    processed_docs.pkl   # Preprocessed documents
  services/              # SOA Services
    preprocessing.py     # Task 1: Data Preprocessing
    representation.py    # Task 2: Document Representation
    indexing.py          # Task 3: Indexing
    query_processing.py  # Task 4: Query Processing
    matching_ranking.py  # Task 5: Matching & Ranking
    api_gateway.py       # Task 6: SOA Architecture
    query_refinement.py  # Task 7: Query Refinement
    evaluation.py        # Task 8: Evaluation
  templates/
    index.html           # Web UI
  main.py                # Entry point
```

## Tasks Implemented

### Task 1: Data Pre-Processing Service
- Text normalization (lowercasing, punctuation removal)
- Tokenization
- Stopword removal
- Stemming (Porter Stemmer)
- Lemmatization (WordNet Lemmatizer)

### Task 2: Document Representation Service
- **VSM with TF-IDF**: Vector space model using TF-IDF weighting
- **BM25**: Probabilistic retrieval model
- **Word Embeddings**: Word2Vec-based representation
- **Hybrid**: Parallel/Serial fusion of multiple methods

### Task 3: Indexing Service
- Inverted index construction
- Positional index for phrase queries
- Term frequency tracking
- Document frequency tracking
- Boolean search support

### Task 4: Query Processing Service
- Query parsing and validation
- Boolean query support (AND, OR, NOT)
- Phrase query support
- Query expansion (WordNet synonyms)

### Task 5: Matching & Ranking Service
- VSM Cosine Similarity ranking
- BM25 scoring and ranking
- Embedding similarity ranking
- Hybrid fusion ranking (Parallel/Serial)

### Task 6: SOA Architecture
- REST API Gateway
- Service orchestration
- Loose coupling between services
- Web UI for search and evaluation

### Task 7: Query Refinement Service
- Pseudo-Relevance Feedback (PRF)
- Rocchio Relevance Feedback
- WordNet-based expansion
- Spelling correction (edit distance)
- Query suggestions

### Task 8: Evaluation Service
- Precision@K (P@5, P@10, P@20)
- Recall
- MAP (Mean Average Precision)
- nDCG@K (Normalized Discounted Cumulative Gain)
- Per-query and overall metrics

## Installation

```bash
# Install dependencies
pip install flask flask-cors numpy scikit-learn nltk ir-datasets

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## Usage

### Running the Web Application

```bash
python main.py
```

Then open http://localhost:5000 in your browser.

### Using the API

#### Initialize the System
```python
from services.api_gateway import IRSystemAPI

api = IRSystemAPI(data_dir='./data', models_dir='./models')
api.initialize_system(sample_size=5000)
```

#### Search
```python
results = api.search("your query", method='hybrid', top_k=10)
for r in results['results']:
    print(f"{r['rank']}. {r['text'][:100]} (score: {r['score']})")
```

#### Evaluate
```python
metrics = api.evaluate(method='bm25', num_queries=100)
print(f"MAP: {metrics['overall']['MAP']:.4f}")
print(f"P@10: {metrics['overall']['MeanP@10']:.4f}")
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/init` | POST | Initialize system |
| `/api/search` | POST | Search documents |
| `/api/evaluate` | POST | Evaluate system |
| `/api/stats` | GET | System statistics |
| `/api/suggest` | GET | Query suggestions |
| `/api/methods` | GET | Available methods |

## Retrieval Methods

- **Hybrid** (default): Parallel fusion of TF-IDF + BM25
- **BM25**: Okapi BM25 probabilistic model
- **VSM**: Vector Space Model with TF-IDF
- **Embedding**: Word2Vec with cosine similarity

## Dataset

- **ANTIQUE**: A Non-Factoid Question Answering Dataset
- 403,000+ documents
- 2,426 queries
- 27,422 relevance judgments
- Downloaded from https://ir-datasets.com

## Design Patterns

- **Service Oriented Architecture (SOA)**: Independent, loosely coupled services
- **Facade Pattern**: API Gateway as unified interface
- **Strategy Pattern**: Pluggable retrieval methods
- **Factory Pattern**: Configurable service creation
