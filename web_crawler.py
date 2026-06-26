"""
Web Crawling Service
Fetches content from URLs and extracts text for indexing
"""
import requests
from bs4 import BeautifulSoup
import re
import time

class WebCrawlerService:
    """
    Service for crawling web pages and extracting relevant content
    Features:
    - URL validation
    - Content extraction (Title, Paragraphs)
    - Basic cleaning
    - User-agent rotation simulation
    """
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.crawled_data = []

    def crawl_url(self, url):
        """Fetch and extract content from a single URL"""
        try:
            # Basic URL validation
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Extract title
            title = soup.title.string if soup.title else url
            
            # Extract text from paragraphs
            paragraphs = soup.find_all('p')
            text_content = ' '.join([p.get_text() for p in paragraphs])
            
            # If no paragraphs, get all text
            if not text_content.strip():
                text_content = soup.get_text()

            # Clean text
            text_content = re.sub(r'\s+', ' ', text_content).strip()
            
            # Limit length for performance
            text_content = text_content[:5000]

            return {
                'url': url,
                'title': title,
                'text': text_content,
                'success': True
            }
        except Exception as e:
            return {
                'url': url,
                'error': str(e),
                'success': False
            }

    def batch_crawl(self, urls):
        """Crawl multiple URLs with a small delay"""
        results = []
        for url in urls:
            if not url.strip():
                continue
            result = self.crawl_url(url.strip())
            results.append(result)
            time.sleep(0.5)  # Polite delay
        
        self.crawled_data = results
        return results

    def get_stats(self):
        """Get crawler statistics"""
        return {
            'pages_crawled': len(self.crawled_data),
            'last_batch_size': len([r for r in self.crawled_data if r.get('success')])
        }
