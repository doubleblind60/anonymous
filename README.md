# Multi-Agent Trading System

A sophisticated multi-agent trading system that uses LangGraph and OpenAI's GPT models to analyze financial market data and make trading decisions. The system employs multiple specialized agents for technical analysis, pattern recognition, and decision-making.

## Overview

This system processes historical market data (OHLC format) and uses LLM-binded agents to:
- Analyze technical indicators
- Identify market patterns and trends
- Make trading decisions (LONG or SHORT)
- Calculate risk-reward ratios
- Simulate trade outcomes with stop-loss and take-profit levels
- Generate comprehensive performance metrics

## Prerequisites

- Python 3.10 or higher
- OpenAI API key
- Required Python packages (see requirements.txt)
- For web interface: Flask and additional web dependencies (included in requirements.txt)

## Installation

1. **Clone or download the project files**

2. **Set up Python environment:**

   **Option A: Using Conda (if installed)**
   ```bash
   # Create a new conda environment with Python 3.10+
   # Recommend 3.10.18, default version of 3.10 download in conda using this cmd
   conda create -n quantagent python=3.10
   
   # Activate the environment
   conda activate quantagent
   
   # Install required dependencies
   pip install -r requirements.txt
   ```
   **Note:** If TA-Lib installation fails, please refer to the official installation guide at https://github.com/ta-lib/ta-lib-python for platform-specific instructions.

3. **Set up your OpenAI API key:**
   - Edit `config.py` and replace the placeholder with your actual OpenAI API key:
   ```python
   OPENAI_API_KEY = "your-openai-api-key-here"
   ```

## Data Format

The system expects CSV files with the following structure:
- **File naming convention:** `{SYMBOL}_{TIMEFRAME}_{NUMBER}.csv`
  - Example: `BTC_4h_1.csv`, `SPX_1h_5.csv`
- **Required columns:**
  - `Datetime`: Timestamp in ISO format
  - `Open`: Opening price
  - `High`: Highest price
  - `Low`: Lowest price
  - `Close`: Closing price

## Usage

### Basic Usage

#### Command Line Interface

Run the main script to process trading data:

```bash
python main.py
```

#### Web Interface

For an interactive web-based interface, run the web server:

```bash
python web_interface.py
```

Then open your browser and navigate to:
- **Main Interface:** http://127.0.0.1:5000

**Web Interface Features:**
- Interactive asset selection (BTC, SPX, NQ, etc.)
- Real-time data fetching from Yahoo Finance
- Custom date/time range selection
- Live trading analysis with AI agents
- Visual chart generation (pattern and trend analysis)
- API key management through the web interface
- Results display with detailed analysis reports

### Configuration

The system is currently configured. Here is a sample about how
to run different asset:

1. **Change the target symbol** in `main.py` (line 405):
   ```python
   for symbol in ["SPX"]:  # Change to your desired symbol
   ```

2. **Modify the data directory** (line 403):
   ```python
   base_dir_4h = Path("data")  # Ensure your 4-hour data is in this directory
   base_dir_1h = Path("data/1h")  # Ensure your 1-hour data is in this directory
   ```

3. **Adjust output directory** (line 406):
   ```python
   base_output_dir = f"output/4h/"
   ```


## Output

The system generates two types of output files:

### 1. Detailed Analysis (`{SYMBOL}_4h_predict3.txt`)
Contains:
- Decision prompts used by the AI
- JSON-formatted trading decisions
- Verification results for each trade
- Accuracy calculations
- Profit/loss simulations
- Performance metrics

### 2. Mathematical Data (`{SYMBOL}_4h_predict3_math.txt`)
Contains:
- CSV-formatted numerical results
- Accuracy rates
- Profit rates
- Risk metrics
- Return on capital (ROC) calculations

### Sample Output Metrics

```
average correct rate is 65.50%
average profit rate is 2.150%
average max roc rate is 8.750%
average min roc is -3.200%

```


## File Structure

```
Submit/
├── main.py                           # Main entry point (CLI)
├── web_interface.py                  # Web server and interface
├── config.py                         # API configuration (gitignored)
├── default_config.py                 # Default settings
├── requirements.txt                  # Python dependencies
├── README.md                         # This documentation
├── color_style.py                    # Color and styling utilities
│
├── data/                             # Market data directory, includes 4h and 1h data
│   ├── 1h/                          # 1-hour timeframe data
│   │   ├── btc/                     # Bitcoin 1h data (100 CSV files)
│   │   ├── cl/                      # Crude Oil 1h data (100 CSV files)
│   │   └── ...
│   ├── btc/                         # Bitcoin 4h data (100 CSV files)
│   ├── cl/                          # Crude Oil 4h data (100 CSV files)
│   └── ...
│
├── templates/                        # Web interface templates
│   ├── demo_new.html                # Main web interface
│   └── output.html                  # Results display page
│
├── assets/                           # Static assets for web interface
│   ├── darklogo.png                 # Logo (dark theme)
│   └── logo.png                     # Logo (light theme)
│
├── output/                         # Analysis results
├── static/                           # Static files directory
│
├── agent_state.py                    # Agent state definitions
├── decision_agent.py                 # Decision-making agent
├── indicator_agent.py                # Technical analysis agent
├── pattern_agent.py                  # Pattern recognition agent
├── trend_agent.py                    # Trend analysis agent
├── trading_graph.py                  # Main trading workflow
├── trading_metrics.py                # Performance calculations
├── graph_setup.py                    # Graph configuration
├── graph_util.py                     # Utility functions
│
├── xgboost_benchmark_main.py         # XGBoost benchmark
├── linear_regression_benchmark.py    # Linear regression benchmark
└── random_benchmark.py               # Random benchmark



```

## Troubleshooting

### Common Issues

1. **API Key Error**: Ensure your OpenAI API key is correctly set in `config.py` or through the web interface
2. **Missing Data**: Verify that CSV files exist in the expected directory structure (for CLI usage)
3. **Import Errors**: Make sure all dependencies are installed via `pip install -r requirements.txt`
4. **Memory Issues**: For large datasets, consider processing smaller batches
5. **Web Interface Issues**: 
   - Ensure Flask dependencies are installed
   - Check that port 5000 is not in use by another application
   - For chart rendering issues, verify that matplotlib is properly installed
   - If charts don't display, check browser console for JavaScript errors

### Data Requirements

- Each CSV file should contain at least 49 rows of data
- The system uses the last 46 rows for analysis (excluding the last 3 for verification)
- Ensure data is in chronological order with proper datetime formatting

## Performance Notes

- The system processes one file at a time to manage memory usage
- Each analysis involves multiple API calls to OpenAI
- Processing time depends on the number of files and API response times
- Results are saved incrementally to prevent data loss

## License

This project is for research and educational purposes. Please ensure compliance with OpenAI's usage policies and any applicable financial regulations when using this system for actual trading decisions.
