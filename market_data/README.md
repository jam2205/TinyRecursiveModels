# Market Data Analysis Module

This module provides an end-to-end pipeline for analyzing financial market data using Phi-4 4-bit model via Ollama API. It leverages Phi-4's long context capability (128k tokens) to analyze comprehensive market data across multiple asset classes.

## Features

- **Multi-Asset Coverage**: Bonds, FX, Precious Metals, Equity Indices
- **Long Context Analysis**: Leverage Phi-4's 128k token context window
- **CPU-Optimized**: Uses 4-bit quantized Phi-4 for efficient CPU inference via Ollama
- **Flexible API**: Analyze individual markets or perform cross-asset analysis
- **Interactive Chat**: Ask questions about markets with data-driven context

## Architecture

```
market_data/
├── __init__.py           # Module exports
├── ollama_client.py      # Ollama API client for Phi-4
├── data_loader.py        # CSV data loading and processing
├── pipeline.py           # End-to-end analysis pipeline
└── README.md            # This file

data/                     # Market data directory
├── bonds/
│   ├── ust2y_tick.csv   # US Treasury 2Y yields
│   ├── ust5y_tick.csv   # US Treasury 5Y yields
│   ├── ust10y_tick.csv  # US Treasury 10Y yields
│   ├── curve_slopes.csv # Yield curve slopes
│   └── move_index.csv   # Bond volatility index
├── fx/
│   ├── dxy.csv          # Dollar Index
│   ├── usdjpy.csv       # USD/JPY
│   ├── eurusd.csv       # EUR/USD
│   └── cross_pairs/     # Additional FX pairs
├── metals/
│   ├── xauusd.csv       # Gold
│   └── xagusd.csv       # Silver
└── indices/
    ├── nq.csv           # NASDAQ futures
    ├── es.csv           # S&P 500 futures
    ├── ym.csv           # Dow Jones futures
    └── rty.csv          # Russell 2000 futures
```

## Prerequisites

### 1. Install Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Or download from https://ollama.ai/download
```

### 2. Start Ollama Server

```bash
ollama serve
```

### 3. Pull Phi-4 4-bit Model

```bash
ollama pull phi4:4bit
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from market_data import MarketDataPipeline

# Initialize pipeline
pipeline = MarketDataPipeline()

# Check if Ollama is running
if not pipeline.ollama.check_health():
    print("Start Ollama with: ollama serve")
    exit(1)

# Analyze bonds
bond_analysis = pipeline.analyze_bonds(nrows=100)
print(bond_analysis)

# Analyze FX markets
fx_analysis = pipeline.analyze_fx(nrows=100)
print(fx_analysis)

# Cross-asset analysis
cross_analysis = pipeline.analyze_cross_asset(nrows=100)
print(cross_analysis)
```

### Interactive Chat

```python
# Ask questions with market data context
answer = pipeline.chat_about_markets(
    "What does the inverted yield curve suggest?",
    include_data=True,
    nrows=100,
    categories=["bonds", "indices"]
)
print(answer)
```

### Command-Line Interface

```bash
# Run all analyses
python market_analysis_example.py --mode all --nrows 100

# Analyze specific market
python market_analysis_example.py --mode bonds --nrows 200

# Interactive chat mode
python market_analysis_example.py --mode chat

# Cross-asset analysis
python market_analysis_example.py --mode cross --nrows 100
```

## Module Components

### OllamaClient

Client for interacting with Ollama API.

```python
from market_data.ollama_client import OllamaClient, OllamaConfig

# Configure client
config = OllamaConfig(
    base_url="http://localhost:11434",
    model="phi4:4bit",
    num_ctx=128000,  # Long context
    temperature=0.7
)

client = OllamaClient(config)

# Generate completion
response = client.generate(
    prompt="Analyze this market data...",
    system="You are a financial analyst."
)

# Streaming completion
for chunk in client.generate_stream(prompt="..."):
    print(chunk, end="", flush=True)

# Chat interface
messages = [
    {"role": "system", "content": "You are a market analyst."},
    {"role": "user", "content": "What does this data suggest?"}
]
response = client.chat(messages)
```

### MarketDataLoader

Load and process market data from CSV files.

```python
from market_data.data_loader import MarketDataLoader

loader = MarketDataLoader()

# Load specific data
ust10y = loader.load_treasury_yield("10y", nrows=100)
gold = loader.load_metal("xauusd", nrows=100)
sp500 = loader.load_index("es", nrows=100)

# Load all data in a category
bonds = loader.load_all_bonds(nrows=100)
fx = loader.load_all_fx(nrows=100)

# Load everything
all_data = loader.load_all_data(nrows=100)

# Get data summary
summary = loader.get_data_summary()
print(summary)
```

### MarketDataPipeline

Complete pipeline combining data loading and AI analysis.

```python
from market_data import MarketDataPipeline

pipeline = MarketDataPipeline()

# Analyze individual markets
bond_analysis = pipeline.analyze_bonds(nrows=100)
fx_analysis = pipeline.analyze_fx(nrows=100)
metals_analysis = pipeline.analyze_metals(nrows=100)
indices_analysis = pipeline.analyze_indices(nrows=100)

# Cross-asset analysis
cross_analysis = pipeline.analyze_cross_asset(nrows=100)

# Custom analysis with your own prompt
custom_analysis = pipeline.analyze_bonds(
    nrows=100,
    custom_prompt="Focus on duration risk and convexity."
)

# Interactive chat
answer = pipeline.chat_about_markets(
    "How are gold and bonds correlated?",
    include_data=True,
    categories=["bonds", "metals"]
)
```

## Configuration

### Ollama Configuration (`OllamaConfig`)

```python
@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "phi4:4bit"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    num_ctx: int = 128000  # Long context window
    repeat_penalty: float = 1.1
    timeout: int = 300
    stream: bool = False
```

### Data Configuration (`MarketDataConfig`)

```python
@dataclass
class MarketDataConfig:
    data_root: str = "data"
    default_nrows: Optional[int] = None
    parse_dates: bool = True
    date_column: str = "timestamp"
```

### YAML Configuration

See `config/market_data.yaml` for full configuration options.

## Data Format

All CSV files should have a timestamp column and relevant market data:

### Bonds
```csv
timestamp,price,bid,ask,volume
2024-01-01 10:00:00,4.50,4.49,4.51,1000
```

### FX / Metals / Indices
```csv
timestamp,price,open,high,low,close,volume
2024-01-01 10:00:00,103.5,103.2,103.8,103.1,103.5,5000
```

### Curve Slopes
```csv
timestamp,slope_2y5y,slope_5y10y,slope_2y10y
2024-01-01 10:00:00,0.15,0.10,0.25
```

## Use Cases

### 1. Market Regime Analysis

```python
analysis = pipeline.analyze_cross_asset(nrows=1000)
# Identifies risk-on/risk-off regimes across assets
```

### 2. Yield Curve Analysis

```python
bond_analysis = pipeline.analyze_bonds(
    nrows=500,
    custom_prompt="Analyze yield curve inversion and recession signals."
)
```

### 3. Safe-Haven Flow Tracking

```python
answer = pipeline.chat_about_markets(
    "Are we seeing safe-haven flows into gold and bonds?",
    categories=["bonds", "metals", "fx"]
)
```

### 4. Cross-Asset Correlation

```python
answer = pipeline.chat_about_markets(
    "How are equity indices correlating with dollar strength?",
    categories=["indices", "fx"]
)
```

## Why Phi-4 4-bit?

1. **Long Context**: 128k token context window allows comprehensive analysis
2. **CPU Efficient**: 4-bit quantization enables fast inference on CPU
3. **Strong Reasoning**: Phi-4 excels at analytical reasoning tasks
4. **Local Deployment**: Runs entirely on your machine via Ollama
5. **Cost Effective**: No API costs, unlimited usage

## Troubleshooting

### Ollama Server Not Running

```bash
# Start the server
ollama serve

# Check if it's running
curl http://localhost:11434/api/tags
```

### Model Not Found

```bash
# Pull the model
ollama pull phi4:4bit

# List available models
ollama list
```

### Out of Memory

```python
# Load less data
pipeline.analyze_bonds(nrows=50)

# Or reduce context window
config = OllamaConfig(num_ctx=32000)
pipeline = MarketDataPipeline(ollama_config=config)
```

### Empty Data Files

The CSV files are initially empty (headers only). Populate them with your market data before running analysis.

## Performance Tips

1. **Limit Data**: Use `nrows` parameter to load only recent data
2. **Reduce Context**: Lower `num_ctx` if memory is constrained
3. **Streaming**: Use `generate_stream()` for real-time output
4. **Batch Analysis**: Run multiple analyses in sequence to reuse loaded data

## Integration with TinyRecursiveModels

This market data module is designed to work alongside the TinyRecursiveModels (TRM) architecture:

- TRM handles puzzle-solving and reasoning tasks
- Market data module handles time-series financial analysis
- Both can share infrastructure and utilities
- Phi-4 provides long-context reasoning for market signals
- TRM provides compact, efficient recursive reasoning

## Future Enhancements

- [ ] Real-time data ingestion from market data APIs
- [ ] Technical indicator calculation (RSI, MACD, Bollinger Bands)
- [ ] Automated signal generation and backtesting
- [ ] Integration with portfolio optimization
- [ ] Multi-model ensemble (Phi-4 + TRM)
- [ ] Web dashboard for visualizations

## Contributing

To add new data sources:

1. Create CSV file in appropriate category directory
2. Add loader method in `MarketDataLoader`
3. Create analysis method in `MarketDataPipeline`
4. Update configuration and documentation

## License

Same as TinyRecursiveModels parent project.

## References

- [Ollama Documentation](https://github.com/ollama/ollama)
- [Phi-4 Model](https://ollama.ai/library/phi4)
- [TinyRecursiveModels](../README.md)
