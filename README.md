# Real-Time Market Sentiment Analyzer

An advanced NLP tool that predicts market trends by analyzing sentiment in financial news headlines using FinBERT. This project automatically fetches stock market news, classifies headlines as Bullish/Bearish/Neutral, and visualizes sentiment trends to identify potential market movements.

## Features

✨ **Real-Time News Processing**
- Automated fetching of stock market headlines from NewsAPI
- Support for multiple stock symbols and custom search queries
- Configurable update frequency for continuous monitoring

🤖 **Advanced NLP Classification**
- FinBERT model for financial sentiment classification
- High-accuracy predictions for financial text
- Confidence scores for each classification
- Support for Bullish, Bearish, and Neutral sentiments

📊 **Comprehensive Visualization**
- Sentiment distribution pie charts
- Confidence score histograms
- Temporal sentiment trend analysis
- Interactive dashboard with summary statistics
- Automatic chart generation and export

💾 **Data Persistence**
- CSV-based data storage for sentiment records
- Historical tracking of all analyzed headlines
- Easy querying and analysis of sentiment trends

## Tech Stack

- **NLP Framework**: HuggingFace Transformers, FinBERT
- **News Source**: NewsAPI
- **Web Scraping**: BeautifulSoup4
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib
- **Deep Learning**: PyTorch
- **Configuration**: Python-dotenv

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Clone/Navigate to the project directory**
```bash
cd "Real-Time Market Sentiment Analyzer"
```

2. **Create a virtual environment (recommended)**
```bash
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure API credentials**
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your NewsAPI key
# Get a free key at: https://newsapi.org
```

5. **Verify installation**
```bash
python main.py
```

## Usage

### Basic Usage - Analyze Recent Stock Market News

```bash
python main.py
```

This will:
- Fetch recent stock market headlines
- Classify each headline using FinBERT
- Display sentiment summary
- Generate visualizations
- Save results to CSV

### Advanced Usage in Python

```python
from src.main import MarketSentimentAnalyzer

# Initialize analyzer
analyzer = MarketSentimentAnalyzer()

# Option 1: Fetch and analyze general market news
analysis = analyzer.fetch_and_analyze(query="stock market", days_back=1)
analyzer.print_results(analysis)
analyzer.generate_visualizations(analysis)

# Option 2: Analyze specific stocks
analysis = analyzer.analyze_specific_stocks(["AAPL", "MSFT", "GOOGL"])
analyzer.print_results(analysis)

# Option 3: Analyze custom headlines
headlines = [
    "Apple Q1 earnings exceed expectations",
    "Tech stocks decline amid interest rate concerns",
    "Microsoft announces new AI initiative"
]
analysis = analyzer.analyze_headlines(headlines, source="Custom")
```

### Continuous Monitoring

For real-time sentiment monitoring at regular intervals:

```python
from src.main import MarketSentimentAnalyzer

analyzer = MarketSentimentAnalyzer()
analyzer.run_continuous(interval_minutes=60)  # Updates every hour
```

## Project Structure

```
Real-Time Market Sentiment Analyzer/
├── main.py                      # Main application entry point
├── requirements.txt             # Python dependencies
├── .env.example                # Environment variables template
├── README.md                    # This file
│
├── src/                        # Source code
│   ├── config.py              # Configuration management
│   ├── news_fetcher.py        # News fetching module
│   ├── sentiment_classifier.py # FinBERT classifier
│   ├── data_handler.py        # Data storage and retrieval
│   └── visualizer.py          # Visualization generation
│
├── data/                        # Data storage directory
│   └── sentiment_data.csv     # Historical sentiment records
│
├── output/                      # Generated visualizations
│   ├── sentiment_distribution.png
│   ├── confidence_distribution.png
│   ├── sentiment_timeline.png
│   └── sentiment_dashboard_*.png
│
├── logs/                        # Application logs
│   └── sentiment_analyzer_*.log
│
└── tests/                       # Unit tests (future)
```

## Configuration

All configuration is managed through the `.env` file. Key settings:

| Variable | Description | Default |
|----------|-------------|---------|
| `NEWS_API_KEY` | NewsAPI authentication key | (required) |
| `UPDATE_FREQUENCY_MINUTES` | Interval for continuous monitoring | 60 |
| `HEADLINES_PER_FETCH` | Number of headlines to fetch per request | 20 |
| `MODEL_NAME` | FinBERT model identifier | `ProsusAI/finbert` |
| `CONFIDENCE_THRESHOLD` | Minimum confidence for reliable predictions | 0.5 |
| `SAVE_VISUALIZATIONS` | Auto-save generated charts | true |

## Output Files

### Data Files
- **sentiment_data.csv**: Contains all analyzed headlines with sentiment labels, confidence scores, and timestamps

### Visualizations
1. **sentiment_distribution.png**: Pie chart showing overall sentiment distribution (Bullish/Neutral/Bearish)
2. **confidence_distribution.png**: Histogram of classification confidence scores
3. **sentiment_timeline.png**: Time-series plot showing sentiment trend over time
4. **sentiment_dashboard_*.png**: Comprehensive dashboard with all key metrics

### Logs
- **sentiment_analyzer_*.log**: Detailed application logs with timestamps

## Model Details

### FinBERT
- Pre-trained BERT model fine-tuned on financial text
- Optimized for financial sentiment analysis
- Labels: 0=Negative/Bearish, 1=Neutral, 2=Positive/Bullish
- Source: [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)

### Performance
- High accuracy on financial news classification
- Confidence scores provide reliability metrics
- Aggregate sentiment score ranges from -1.0 (Bearish) to 1.0 (Bullish)

## API Keys & Authentication

### NewsAPI Setup
1. Visit [https://newsapi.org](https://newsapi.org)
2. Sign up for a free account
3. Get your API key from the dashboard
4. Add to `.env` file as `NEWS_API_KEY=your_key_here`

**Free Tier Limits:**
- 500 requests per day
- News from last 30 days
- One search per request

## Troubleshooting

### "API key not configured" Error
**Solution**: Ensure `.env` file exists in the project root with a valid `NEWS_API_KEY`

### Model Download Fails
**Solution**: The FinBERT model downloads automatically on first run. Ensure internet connection and sufficient disk space (~500MB)

### No Articles Found
**Solution**: 
- Verify your NewsAPI key is valid
- Check that your search query returns results on newsapi.org
- Ensure date range hasn't exceeded 30 days (free tier limitation)

### Memory Issues During Classification
**Solution**: Reduce `HEADLINES_PER_FETCH` or process headlines in smaller batches

## Example Analysis Output

```
======================================================================
MARKET SENTIMENT ANALYSIS RESULTS
======================================================================
Timestamp: 2026-02-06T14:30:25.123456

Total Headlines Analyzed: 20
  • Bullish:   8 ( 40.0%)
  • Neutral:   7 ( 35.0%)
  • Bearish:   5 ( 25.0%)

Aggregate Score: 0.150 (Range: -1.0 to 1.0)

Top Headlines:
----------------------------------------------------------------------

1. [Bullish] (94.2% confidence)
   Apple Q1 earnings exceed expectations, stock surges...

2. [Bullish] (89.7% confidence)
   Tech giants announce strong growth prospects...

3. [Neutral] (76.3% confidence)
   Markets remain stable amid economic data...
======================================================================
```

## Future Enhancements

- [ ] Real-time streaming data from multiple news sources
- [ ] Advanced sentiment analysis combining multiple models
- [ ] Integration with trading APIs for actionable signals
- [ ] Web dashboard for real-time monitoring
- [ ] Machine learning model for market prediction
- [ ] Email/SMS alerts for significant sentiment shifts
- [ ] Multi-language support
- [ ] Advanced statistical analysis and correlation studies

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is open source and available under the MIT License.

## Disclaimer

This tool is for educational and research purposes only. Sentiment analysis should not be used as the sole basis for investment decisions. Always conduct thorough research and consult with financial advisors before making trading decisions.

## Support

For issues, questions, or suggestions, please open an issue in the project repository or contact the development team.

---

**Last Updated**: February 6, 2026  
**Version**: 1.0.0
