import requests
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from config import Config

logger = logging.getLogger(__name__)

class NewsFetcher:
    """Fetches stock market news headlines from NewsAPI"""
    
    def __init__(self):
        self.api_key = Config.NEWS_API_KEY
        self.api_url = Config.NEWS_API_URL
        self.headlines_per_fetch = Config.HEADLINES_PER_FETCH
        
        if not self.api_key:
            logger.warning("NEWS_API_KEY not set. NewsAPI fetching will not work.")
    
    def fetch_stock_news(self, query: str = "stock market", days_back: int = 1) -> List[Dict]:
        """
        Fetch stock market news headlines
        
        Args:
            query: Search query for news (default: "stock market")
            days_back: Number of days to look back (default: 1)
        
        Returns:
            List of articles with headline, source, date, and URL
        """
        if not self.api_key:
            logger.error("API key not configured. Cannot fetch news.")
            return []
        
        try:
            # Calculate date range
            from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
            to_date = datetime.utcnow().strftime("%Y-%m-%d")
            
            params = {
                "q": query,
                "fromDate": from_date,
                "toDate": to_date,
                "sortBy": "publishedAt",
                "language": "en",
                "pageSize": self.headlines_per_fetch,
                "apiKey": self.api_key
            }
            
            response = requests.get(self.api_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get("status") != "ok":
                logger.error(f"API Error: {data.get('message', 'Unknown error')}")
                return []
            
            articles = []
            for article in data.get("articles", []):
                articles.append({
                    "title": article.get("title", ""),
                    "description": article.get("description", ""),
                    "url": article.get("url", ""),
                    "source": article.get("source", {}).get("name", ""),
                    "published_at": article.get("publishedAt", ""),
                    "image_url": article.get("urlToImage", "")
                })
            
            logger.info(f"Successfully fetched {len(articles)} articles")
            return articles
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching news: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error while fetching news: {e}")
            return []
    
    def fetch_specific_stocks(self, symbols: List[str]) -> List[Dict]:
        """
        Fetch news for specific stock symbols
        
        Args:
            symbols: List of stock symbols (e.g., ["AAPL", "MSFT"])
        
        Returns:
            List of articles for the given stock symbols
        """
        all_articles = []
        
        for symbol in symbols:
            try:
                articles = self.fetch_stock_news(query=symbol, days_back=1)
                all_articles.extend(articles)
            except Exception as e:
                logger.error(f"Error fetching news for {symbol}: {e}")
        
        # Remove duplicates based on URL
        unique_articles = {article["url"]: article for article in all_articles}
        logger.info(f"Fetched {len(unique_articles)} unique articles for {len(symbols)} symbols")
        
        return list(unique_articles.values())
