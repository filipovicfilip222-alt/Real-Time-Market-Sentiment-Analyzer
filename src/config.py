import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for the Market Sentiment Analyzer"""
    
    # API Configuration
    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
    NEWS_API_URL = "https://newsapi.org/v2/everything"
    
    # Application Settings
    UPDATE_FREQUENCY_MINUTES = int(os.getenv("UPDATE_FREQUENCY_MINUTES", 60))
    HEADLINES_PER_FETCH = int(os.getenv("HEADLINES_PER_FETCH", 20))
    
    # Data Storage
    DATA_STORAGE_FORMAT = os.getenv("DATA_STORAGE_FORMAT", "csv")
    DATA_PATH = os.getenv("DATA_PATH", "./data")
    
    # Model Configuration
    MODEL_NAME = os.getenv("MODEL_NAME", "ProsusAI/finbert")
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
    
    # Output Configuration
    SAVE_VISUALIZATIONS = os.getenv("SAVE_VISUALIZATIONS", "true").lower() == "true"
    OUTPUT_PATH = os.getenv("OUTPUT_PATH", "./output")
    
    # Ensure necessary directories exist
    @staticmethod
    def setup_directories():
        """Create necessary directories if they don't exist"""
        for directory in [Config.DATA_PATH, Config.OUTPUT_PATH, "./logs"]:
            os.makedirs(directory, exist_ok=True)
