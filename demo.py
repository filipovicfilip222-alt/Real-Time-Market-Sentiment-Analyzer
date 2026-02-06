"""
Utility functions for testing and debugging sentiment analyzer
"""
import logging
from typing import List, Dict
from src.sentiment_classifier import SentimentClassifier

logger = logging.getLogger(__name__)

class AnalyzerDemo:
    """Demo utilities for testing the sentiment analyzer"""
    
    @staticmethod
    def test_classifier_with_sample_headlines():
        """Test the classifier with sample financial headlines"""
        
        sample_headlines = [
            "Apple stock reaches all-time high on strong iPhone sales",
            "Tech stocks plunge amid recession fears",
            "Market closes mixed as investors digest earnings reports",
            "Federal Reserve raises interest rates by 0.5%",
            "Tesla announces record quarterly profit",
            "Cryptocurrency market experiences significant volatility",
            "Major bank reports quarterly loss exceeding expectations",
            "New vaccine candidate shows promising results in trials",
            "Supply chain disruptions impact manufacturing sector",
            "Energy sector rallies on geopolitical tensions"
        ]
        
        print("\n" + "="*80)
        print("SAMPLE HEADLINE CLASSIFICATION TEST")
        print("="*80 + "\n")
        
        classifier = SentimentClassifier()
        results = classifier.classify_headlines(sample_headlines)
        
        for i, result in enumerate(results, 1):
            print(f"{i:2d}. [{result['sentiment']:8s}] (Confidence: {result['confidence']*100:5.1f}%)")
            print(f"    {result['headline']}")
            print(f"    Scores - Bullish: {result['scores']['Bullish']:.3f}, "
                  f"Neutral: {result['scores']['Neutral']:.3f}, "
                  f"Bearish: {result['scores']['Bearish']:.3f}\n")
        
        summary = classifier.get_sentiment_summary(results)
        print("="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        print(f"Total Headlines: {summary['total']}")
        print(f"Bullish: {summary['bullish']} ({summary['bullish_percent']:.1f}%)")
        print(f"Neutral: {summary['neutral']} ({summary['neutral_percent']:.1f}%)")
        print(f"Bearish: {summary['bearish']} ({summary['bearish_percent']:.1f}%)")
        print(f"Aggregate Score: {summary['aggregate_score']:.3f}\n")
        
        return results, summary

if __name__ == "__main__":
    # Setup logging for demo
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    AnalyzerDemo.test_classifier_with_sample_headlines()
