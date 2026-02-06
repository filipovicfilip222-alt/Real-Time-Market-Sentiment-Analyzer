import os
import logging
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import csv
import numpy as np
from config import Config

logger = logging.getLogger(__name__)

class Visualizer:
    """Creates visualizations for sentiment trends and analysis"""
    
    def __init__(self):
        self.output_path = Config.OUTPUT_PATH
        self.save_visualizations = Config.SAVE_VISUALIZATIONS
        
        # Ensure output directory exists
        os.makedirs(self.output_path, exist_ok=True)
        
        # Set matplotlib style
        plt.style.use("seaborn-v0_8-darkgrid")
    
    def plot_sentiment_distribution(self, summary: Dict, title: str = "Sentiment Distribution", 
                                   filename: str = "sentiment_distribution.png") -> bool:
        """
        Create pie chart of sentiment distribution
        
        Args:
            summary: Dictionary with bullish, neutral, bearish counts
            title: Chart title
            filename: Output filename
        
        Returns:
            True if successful, False otherwise
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            labels = ["Bullish", "Neutral", "Bearish"]
            sizes = [summary.get("bullish", 0), summary.get("neutral", 0), summary.get("bearish", 0)]
            colors = ["#2ecc71", "#f39c12", "#e74c3c"]
            explode = (0.05, 0, 0.05)
            
            ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct="%1.1f%%",
                  shadow=True, startangle=90, textprops={"fontsize": 12, "weight": "bold"})
            
            ax.set_title(title, fontsize=14, weight="bold", pad=20)
            plt.tight_layout()
            
            if self.save_visualizations:
                filepath = os.path.join(self.output_path, filename)
                plt.savefig(filepath, dpi=300, bbox_inches="tight")
                logger.info(f"Saved visualization: {filepath}")
            
            plt.close()
            return True
        
        except Exception as e:
            logger.error(f"Error creating sentiment distribution chart: {e}")
            return False
    
    def plot_sentiment_timeline(self, data_filepath: str, title: str = "Sentiment Trend Over Time",
                               filename: str = "sentiment_timeline.png") -> bool:
        """
        Create line chart showing sentiment trend over time
        
        Args:
            data_filepath: Path to CSV file with sentiment data
            title: Chart title
            filename: Output filename
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Read data from CSV
            timestamps = []
            sentiments = []
            
            with open(data_filepath, "r", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    timestamps.append(datetime.fromisoformat(row["timestamp"]))
                    sentiments.append(row["sentiment"])
            
            if not timestamps:
                logger.warning("No data to visualize")
                return False
            
            # Convert sentiments to numeric values
            sentiment_values = {
                "Bullish": 1,
                "Neutral": 0,
                "Bearish": -1
            }
            numeric_sentiments = [sentiment_values.get(s, 0) for s in sentiments]
            
            # Create chart
            fig, ax = plt.subplots(figsize=(14, 6))
            
            ax.scatter(timestamps, numeric_sentiments, alpha=0.6, s=100, c=numeric_sentiments, 
                      cmap="RdYlGn", vmin=-1, vmax=1)
            
            # Add trend line
            if len(timestamps) > 1:
                z = np.polyfit(range(len(numeric_sentiments)), numeric_sentiments, 2)
                p = np.poly1d(z)
                ax.plot(timestamps, p(range(len(numeric_sentiments))), "r--", alpha=0.8, linewidth=2, label="Trend")
            
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.set_ylabel("Sentiment", fontsize=12, weight="bold")
            ax.set_xlabel("Date/Time", fontsize=12, weight="bold")
            ax.set_title(title, fontsize=14, weight="bold", pad=20)
            ax.set_ylim(-1.5, 1.5)
            ax.set_yticks([-1, 0, 1])
            ax.set_yticklabels(["Bearish", "Neutral", "Bullish"])
            
            # Format x-axis
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=max(1, len(timestamps)//6)))
            plt.xticks(rotation=45, ha="right")
            
            ax.legend()
            plt.tight_layout()
            
            if self.save_visualizations:
                filepath = os.path.join(self.output_path, filename)
                plt.savefig(filepath, dpi=300, bbox_inches="tight")
                logger.info(f"Saved visualization: {filepath}")
            
            plt.close()
            return True
        
        except Exception as e:
            logger.error(f"Error creating sentiment timeline chart: {e}")
            return False
    
    def plot_confidence_distribution(self, results: List[Dict], title: str = "Classification Confidence Distribution",
                                    filename: str = "confidence_distribution.png") -> bool:
        """
        Create histogram of classification confidence scores
        
        Args:
            results: List of classification results
            title: Chart title
            filename: Output filename
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if not results:
                logger.warning("No results to visualize")
                return False
            
            confidences = [r.get("confidence", 0) for r in results]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.hist(confidences, bins=20, color="#3498db", alpha=0.7, edgecolor="black")
            ax.axvline(x=sum(confidences)/len(confidences), color="red", linestyle="--", 
                      linewidth=2, label=f"Mean: {sum(confidences)/len(confidences):.2f}")
            
            ax.set_xlabel("Confidence Score", fontsize=12, weight="bold")
            ax.set_ylabel("Frequency", fontsize=12, weight="bold")
            ax.set_title(title, fontsize=14, weight="bold", pad=20)
            ax.legend()
            plt.tight_layout()
            
            if self.save_visualizations:
                filepath = os.path.join(self.output_path, filename)
                plt.savefig(filepath, dpi=300, bbox_inches="tight")
                logger.info(f"Saved visualization: {filepath}")
            
            plt.close()
            return True
        
        except Exception as e:
            logger.error(f"Error creating confidence distribution chart: {e}")
            return False
    
    def create_dashboard(self, summary: Dict, results: List[Dict], data_filepath: str,
                        filename: str = "sentiment_dashboard.png") -> bool:
        """
        Create a comprehensive dashboard with multiple charts
        
        Args:
            summary: Sentiment summary statistics
            results: List of classification results
            data_filepath: Path to data file for timeline
            filename: Output filename
        
        Returns:
            True if successful, False otherwise
        """
        try:
            fig = plt.figure(figsize=(16, 10))
            
            # Sentiment distribution pie chart
            ax1 = plt.subplot(2, 2, 1)
            labels = ["Bullish", "Neutral", "Bearish"]
            sizes = [summary.get("bullish", 0), summary.get("neutral", 0), summary.get("bearish", 0)]
            colors = ["#2ecc71", "#f39c12", "#e74c3c"]
            ax1.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
            ax1.set_title("Sentiment Distribution", weight="bold", fontsize=12)
            
            # Confidence histogram
            ax2 = plt.subplot(2, 2, 2)
            confidences = [r.get("confidence", 0) for r in results]
            ax2.hist(confidences, bins=15, color="#3498db", alpha=0.7, edgecolor="black")
            ax2.set_xlabel("Confidence Score")
            ax2.set_ylabel("Frequency")
            ax2.set_title("Confidence Distribution", weight="bold", fontsize=12)
            
            # Sentiment counts bar chart
            ax3 = plt.subplot(2, 2, 3)
            sentiments = ["Bullish", "Neutral", "Bearish"]
            counts = [summary.get("bullish", 0), summary.get("neutral", 0), summary.get("bearish", 0)]
            bars = ax3.bar(sentiments, counts, color=colors, alpha=0.7, edgecolor="black")
            ax3.set_ylabel("Count")
            ax3.set_title("Sentiment Counts", weight="bold", fontsize=12)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f"{int(height)}", ha="center", va="bottom", weight="bold")
            
            # Summary statistics text
            ax4 = plt.subplot(2, 2, 4)
            ax4.axis("off")
            
            summary_text = f"""
SENTIMENT ANALYSIS SUMMARY
{'=' * 40}

Total Headlines: {summary.get('total', 0)}
Bullish: {summary.get('bullish', 0)} ({summary.get('bullish_percent', 0):.1f}%)
Neutral: {summary.get('neutral', 0)} ({summary.get('neutral_percent', 0):.1f}%)
Bearish: {summary.get('bearish', 0)} ({summary.get('bearish_percent', 0):.1f}%)

Aggregate Score: {summary.get('aggregate_score', 0):.2f}
Average Confidence: {sum(confidences)/len(confidences) if confidences else 0:.2f}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            ax4.text(0.1, 0.5, summary_text, fontsize=11, family="monospace",
                    verticalalignment="center", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
            
            plt.suptitle("Real-Time Market Sentiment Dashboard", fontsize=16, weight="bold", y=0.98)
            plt.tight_layout()
            
            if self.save_visualizations:
                filepath = os.path.join(self.output_path, filename)
                plt.savefig(filepath, dpi=300, bbox_inches="tight")
                logger.info(f"Saved dashboard: {filepath}")
            
            plt.close()
            return True
        
        except Exception as e:
            logger.error(f"Error creating dashboard: {e}")
            return False
