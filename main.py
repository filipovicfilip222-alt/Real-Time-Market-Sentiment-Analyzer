import sys
import os
import logging
import time
from datetime import datetime
from typing import List

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import Config
from news_fetcher import NewsFetcher
from sentiment_classifier import SentimentClassifier
from data_handler import DataHandler
from visualizer import Visualizer

# Configure logging
def setup_logging():
    """Configure logging for the application"""
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"sentiment_analyzer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

logger = setup_logging()

class MarketSentimentAnalyzer:
    """Main application class for Real-Time Market Sentiment Analysis"""
    
    def __init__(self):
        """Initialize the analyzer with all components"""
        logger.info("Initializing Market Sentiment Analyzer...")
        
        Config.setup_directories()
        
        self.news_fetcher = NewsFetcher()
        self.classifier = SentimentClassifier()
        self.data_handler = DataHandler()
        self.visualizer = Visualizer()
        
        logger.info("Initialization complete")
    
    def analyze_headlines(self, headlines: List[str], source: str = "unknown") -> dict:
        """
        Analyze a list of headlines
        
        Args:
            headlines: List of news headlines
            source: Source of the headlines
        
        Returns:
            Dictionary with analysis results
        """
        logger.info(f"Analyzing {len(headlines)} headlines from {source}")
        
        # Classify headlines
        results = self.classifier.classify_headlines(headlines)
        
        # Add source information
        for result in results:
            result["source"] = source
        
        # Save results
        self.data_handler.save_classification_results(results)
        
        # Get summary
        summary = self.classifier.get_sentiment_summary(results)
        
        logger.info(f"Analysis complete: {summary['bullish']} Bullish, "
                   f"{summary['neutral']} Neutral, {summary['bearish']} Bearish")
        
        return {
            "results": results,
            "summary": summary,
            "timestamp": datetime.now().isoformat()
        }
    
    def fetch_and_analyze(self, query: str = "stock market", days_back: int = 1):
        """
        Fetch news and analyze sentiment in one operation
        
        Args:
            query: Search query for news
            days_back: Number of days to look back
        
        Returns:
            Analysis results
        """
        logger.info(f"Fetching and analyzing news for query: '{query}' (last {days_back} day(s))")
        
        # Fetch news
        articles = self.news_fetcher.fetch_stock_news(query=query, days_back=days_back)
        
        if not articles:
            logger.warning("No articles found")
            return {"error": "No articles found"}
        
        # Extract headlines
        headlines = [article["title"] for article in articles]
        
        # Analyze
        analysis = self.analyze_headlines(headlines, source=query)
        
        # Add article metadata
        for i, result in enumerate(analysis["results"]):
            if i < len(articles):
                result["article_url"] = articles[i]["url"]
                result["published_at"] = articles[i]["published_at"]
        
        return analysis
    
    def analyze_specific_stocks(self, symbols: List[str]):
        """
        Fetch and analyze news for specific stock symbols
        
        Args:
            symbols: List of stock symbols (e.g., ["AAPL", "MSFT"])
        
        Returns:
            Combined analysis results
        """
        logger.info(f"Analyzing stocks: {', '.join(symbols)}")
        
        articles = self.news_fetcher.fetch_specific_stocks(symbols)
        
        if not articles:
            logger.warning("No articles found for stocks")
            return {"error": "No articles found"}
        
        headlines = [article["title"] for article in articles]
        analysis = self.analyze_headlines(headlines, source=", ".join(symbols))
        
        # Add article metadata
        for i, result in enumerate(analysis["results"]):
            if i < len(articles):
                result["article_url"] = articles[i]["url"]
                result["source_name"] = articles[i]["source"]
                result["published_at"] = articles[i]["published_at"]
        
        return analysis
    
    def generate_visualizations(self, analysis_results: dict):
        """
        Generate visualizations from analysis results
        
        Args:
            analysis_results: Results from analyze_headlines()
        """
        logger.info("Generating visualizations...")
        
        summary = analysis_results.get("summary", {})
        results = analysis_results.get("results", [])
        data_file = self.data_handler.get_data_file("sentiment_data.csv")
        
        # Create individual visualizations
        self.visualizer.plot_sentiment_distribution(summary, 
            title=f"Market Sentiment Distribution - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        self.visualizer.plot_confidence_distribution(results,
            title=f"Classification Confidence - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Create dashboard if we have sufficient data
        if os.path.exists(data_file):
            try:
                self.visualizer.create_dashboard(summary, results, data_file,
                    filename=f"sentiment_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            except Exception as e:
                logger.warning(f"Could not create timeline visualization: {e}")
        
        logger.info("Visualizations saved to output directory")
    
    def print_results(self, analysis_results: dict):
        """
        Print analysis results to console
        
        Args:
            analysis_results: Results from analyze_headlines()
        """
        summary = analysis_results.get("summary", {})
        results = analysis_results.get("results", [])
        
        print("\n" + "="*70)
        print("MARKET SENTIMENT ANALYSIS RESULTS")
        print("="*70)
        print(f"Timestamp: {analysis_results.get('timestamp', 'N/A')}")
        print(f"\nTotal Headlines Analyzed: {summary.get('total', 0)}")
        print(f"  • Bullish:  {summary.get('bullish', 0):3d} ({summary.get('bullish_percent', 0):5.1f}%)")
        print(f"  • Neutral:  {summary.get('neutral', 0):3d} ({summary.get('neutral_percent', 0):5.1f}%)")
        print(f"  • Bearish:  {summary.get('bearish', 0):3d} ({summary.get('bearish_percent', 0):5.1f}%)")
        print(f"\nAggregate Score: {summary.get('aggregate_score', 0):.3f} (Range: -1.0 to 1.0)")
        print("\nTop Headlines:")
        print("-" * 70)
        
        # Sort by confidence and print top headlines
        sorted_results = sorted(results, key=lambda x: x.get("confidence", 0), reverse=True)
        for i, result in enumerate(sorted_results[:5], 1):
            print(f"\n{i}. [{result.get('sentiment')}] ({result.get('confidence')*100:.1f}% confidence)")
            print(f"   {result.get('headline', 'N/A')[:100]}...")
        
        print("\n" + "="*70 + "\n")
    
    def run_continuous(self, interval_minutes: int = None):
        """
        Run sentiment analysis continuously at specified intervals
        
        Args:
            interval_minutes: Minutes between updates (uses config default if None)
        """
        if interval_minutes is None:
            interval_minutes = Config.UPDATE_FREQUENCY_MINUTES
        
        logger.info(f"Starting continuous analysis (interval: {interval_minutes} minutes)")
        
        try:
            while True:
                logger.info("Starting sentiment analysis cycle...")
                
                # Fetch and analyze
                analysis = self.fetch_and_analyze(query="stock market", days_back=1)
                
                # Generate visualizations
                if "error" not in analysis:
                    self.generate_visualizations(analysis)
                    self.print_results(analysis)
                
                # Wait for next cycle
                logger.info(f"Waiting {interval_minutes} minutes until next analysis...")
                time.sleep(interval_minutes * 60)
        
        except KeyboardInterrupt:
            logger.info("Continuous analysis stopped by user")
        except Exception as e:
            logger.error(f"Error in continuous analysis: {e}", exc_info=True)

def main():
    """Main entry point"""
    print("\n" + "="*70)
    print("REAL-TIME MARKET SENTIMENT ANALYZER")
    print("="*70 + "\n")
    
    # Initialize analyzer
    analyzer = MarketSentimentAnalyzer()
    
    # Demo: Analyze stock market news
    print("Running sentiment analysis on recent stock market news...\n")
    
    try:
        analysis = analyzer.fetch_and_analyze(query="stock market", days_back=1)
        
        if "error" not in analysis:
            analyzer.print_results(analysis)
            analyzer.generate_visualizations(analysis)
            print("✓ Analysis complete. Check the 'output' directory for visualizations.")
        else:
            print(f"✗ Analysis failed: {analysis['error']}")
            print("\nNote: Make sure to set up your .env file with a NewsAPI key.")
            print("1. Copy .env.example to .env")
            print("2. Get a free API key from https://newsapi.org")
            print("3. Add your key to the NEWS_API_KEY field in .env")
    
    except Exception as e:
        logger.error(f"Error in main: {e}", exc_info=True)
        print(f"\n✗ Error: {e}")

if __name__ == "__main__":
    main()
