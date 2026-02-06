import logging
from typing import Dict, List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import Config

logger = logging.getLogger(__name__)

class SentimentClassifier:
    """Classifies market sentiment using FinBERT model"""
    
    def __init__(self):
        self.model_name = Config.MODEL_NAME
        self.confidence_threshold = Config.CONFIDENCE_THRESHOLD
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading model: {self.model_name}")
        logger.info(f"Using device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            # FinBERT labels: 0=negative, 1=neutral, 2=positive
            self.label_map = {0: "Bearish", 1: "Neutral", 2: "Bullish"}
            
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def classify_headline(self, headline: str) -> Dict:
        """
        Classify a single headline
        
        Args:
            headline: News headline text
        
        Returns:
            Dictionary with sentiment label and confidence scores
        """
        try:
            # Tokenize input
            inputs = self.tokenizer(headline, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)[0]
            
            # Get top prediction
            pred_label = torch.argmax(probs).item()
            confidence = probs[pred_label].item()
            
            # Get all probabilities
            sentiment_scores = {
                self.label_map[0]: probs[0].item(),
                self.label_map[1]: probs[1].item(),
                self.label_map[2]: probs[2].item()
            }
            
            return {
                "sentiment": self.label_map[pred_label],
                "confidence": confidence,
                "scores": sentiment_scores,
                "headline": headline
            }
        
        except Exception as e:
            logger.error(f"Error classifying headline: {e}")
            return {
                "sentiment": "Neutral",
                "confidence": 0.0,
                "scores": {"Bearish": 0.0, "Neutral": 1.0, "Bullish": 0.0},
                "headline": headline,
                "error": str(e)
            }
    
    def classify_headlines(self, headlines: List[str]) -> List[Dict]:
        """
        Classify multiple headlines
        
        Args:
            headlines: List of news headline texts
        
        Returns:
            List of classification results
        """
        results = []
        
        logger.info(f"Classifying {len(headlines)} headlines")
        
        for i, headline in enumerate(headlines):
            result = self.classify_headline(headline)
            results.append(result)
            
            if (i + 1) % 5 == 0:
                logger.debug(f"Processed {i + 1}/{len(headlines)} headlines")
        
        logger.info(f"Classification complete. Bullish: {sum(1 for r in results if r['sentiment'] == 'Bullish')}, "
                   f"Neutral: {sum(1 for r in results if r['sentiment'] == 'Neutral')}, "
                   f"Bearish: {sum(1 for r in results if r['sentiment'] == 'Bearish')}")
        
        return results
    
    def get_sentiment_summary(self, results: List[Dict]) -> Dict:
        """
        Get summary statistics from classification results
        
        Args:
            results: List of classification results
        
        Returns:
            Dictionary with sentiment distribution and aggregate score
        """
        if not results:
            return {
                "total": 0,
                "bullish": 0,
                "neutral": 0,
                "bearish": 0,
                "bullish_percent": 0.0,
                "neutral_percent": 0.0,
                "bearish_percent": 0.0,
                "aggregate_score": 0.0
            }
        
        bullish = sum(1 for r in results if r["sentiment"] == "Bullish")
        neutral = sum(1 for r in results if r["sentiment"] == "Neutral")
        bearish = sum(1 for r in results if r["sentiment"] == "Bearish")
        total = len(results)
        
        # Calculate aggregate score (-1 to 1, where positive = bullish)
        aggregate_score = (bullish - bearish) / total if total > 0 else 0
        
        return {
            "total": total,
            "bullish": bullish,
            "neutral": neutral,
            "bearish": bearish,
            "bullish_percent": (bullish / total * 100) if total > 0 else 0,
            "neutral_percent": (neutral / total * 100) if total > 0 else 0,
            "bearish_percent": (bearish / total * 100) if total > 0 else 0,
            "aggregate_score": aggregate_score
        }
