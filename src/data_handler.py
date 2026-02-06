import os
import csv
import logging
from datetime import datetime
from typing import List, Dict, Optional
from config import Config

logger = logging.getLogger(__name__)

class DataHandler:
    """Manages storage and retrieval of sentiment data"""
    
    def __init__(self):
        self.data_path = Config.DATA_PATH
        self.storage_format = Config.DATA_STORAGE_FORMAT
        
        # Ensure data directory exists
        os.makedirs(self.data_path, exist_ok=True)
    
    def get_data_file(self, filename: str = "sentiment_data.csv") -> str:
        """Get full path to data file"""
        return os.path.join(self.data_path, filename)
    
    def save_classification_results(self, results: List[Dict], filename: str = "sentiment_data.csv") -> bool:
        """
        Save classification results to file
        
        Args:
            results: List of classification results
            filename: Name of the file to save to
        
        Returns:
            True if successful, False otherwise
        """
        try:
            filepath = self.get_data_file(filename)
            
            if self.storage_format == "csv":
                return self._save_to_csv(results, filepath)
            else:
                logger.error(f"Unsupported storage format: {self.storage_format}")
                return False
        
        except Exception as e:
            logger.error(f"Error saving classification results: {e}")
            return False
    
    def _save_to_csv(self, results: List[Dict], filepath: str) -> bool:
        """Save results to CSV file"""
        try:
            file_exists = os.path.exists(filepath)
            
            with open(filepath, "a", newline="", encoding="utf-8") as csvfile:
                fieldnames = ["timestamp", "headline", "sentiment", "confidence", 
                             "bullish_score", "neutral_score", "bearish_score", "source"]
                
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                # Write header only if file is new
                if not file_exists:
                    writer.writeheader()
                
                for result in results:
                    writer.writerow({
                        "timestamp": datetime.now().isoformat(),
                        "headline": result.get("headline", ""),
                        "sentiment": result.get("sentiment", ""),
                        "confidence": result.get("confidence", 0.0),
                        "bullish_score": result.get("scores", {}).get("Bullish", 0.0),
                        "neutral_score": result.get("scores", {}).get("Neutral", 0.0),
                        "bearish_score": result.get("scores", {}).get("Bearish", 0.0),
                        "source": result.get("source", "")
                    })
            
            logger.info(f"Saved {len(results)} results to {filepath}")
            return True
        
        except Exception as e:
            logger.error(f"Error saving to CSV: {e}")
            return False
    
    def load_sentiment_data(self, filename: str = "sentiment_data.csv", limit: int = None) -> List[Dict]:
        """
        Load sentiment data from file
        
        Args:
            filename: Name of the file to load from
            limit: Maximum number of rows to load (None for all)
        
        Returns:
            List of sentiment records
        """
        try:
            filepath = self.get_data_file(filename)
            
            if not os.path.exists(filepath):
                logger.warning(f"Data file not found: {filepath}")
                return []
            
            data = []
            with open(filepath, "r", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for i, row in enumerate(reader):
                    if limit and i >= limit:
                        break
                    data.append(row)
            
            logger.info(f"Loaded {len(data)} records from {filepath}")
            return data
        
        except Exception as e:
            logger.error(f"Error loading sentiment data: {e}")
            return []
    
    def get_sentiment_distribution(self, filename: str = "sentiment_data.csv") -> Dict:
        """
        Get sentiment distribution from stored data
        
        Args:
            filename: Name of the file to analyze
        
        Returns:
            Dictionary with sentiment counts and percentages
        """
        try:
            data = self.load_sentiment_data(filename)
            
            if not data:
                return {
                    "total": 0,
                    "bullish": 0,
                    "neutral": 0,
                    "bearish": 0,
                    "bullish_percent": 0.0,
                    "neutral_percent": 0.0,
                    "bearish_percent": 0.0
                }
            
            bullish = sum(1 for row in data if row.get("sentiment") == "Bullish")
            neutral = sum(1 for row in data if row.get("sentiment") == "Neutral")
            bearish = sum(1 for row in data if row.get("sentiment") == "Bearish")
            total = len(data)
            
            return {
                "total": total,
                "bullish": bullish,
                "neutral": neutral,
                "bearish": bearish,
                "bullish_percent": (bullish / total * 100) if total > 0 else 0,
                "neutral_percent": (neutral / total * 100) if total > 0 else 0,
                "bearish_percent": (bearish / total * 100) if total > 0 else 0
            }
        
        except Exception as e:
            logger.error(f"Error getting sentiment distribution: {e}")
            return {}
    
    def clear_data(self, filename: str = "sentiment_data.csv") -> bool:
        """
        Clear all data from file
        
        Args:
            filename: Name of the file to clear
        
        Returns:
            True if successful, False otherwise
        """
        try:
            filepath = self.get_data_file(filename)
            if os.path.exists(filepath):
                os.remove(filepath)
                logger.info(f"Cleared data file: {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error clearing data: {e}")
            return False
