# Bond Market Signal Engine

A tiny recursive model system for generating cross-asset trading signals from bond market microstructure.

## Overview

This system applies recursive reasoning (inspired by TRM - Tiny Recursive Models) to bond market data, learning cross-asset relationships and generating actionable trading signals for FX, metals, and equity indices.

## Architecture

```
┌────────────────────┐
│  Raw Bond Data     │
│  (2Y, 5Y, 10Y, YC) │
└─────────┬──────────┘
          │
          ▼
┌────────────────────────────┐
│  Feature Extraction Layer  │
│  - Rate changes (bps)      │
│  - Velocity of change      │
│  - Curve slope deltas      │
│  - Vol regime (MOVE)       │
└─────────┬──────────────────┘
          │
          ▼
┌──────────────────────────────────────┐
│   Auto-Labeling Engine (Rule-Based) │
│   - FrontEndSpike                    │
│   - IntermediateDriftUp/Down         │
│   - RealYieldUp/Down                 │
│   - Bull/Bear Steepening             │
│   - FX/Metals/Indices reaction tags  │
└─────────────┬────────────────────────┘
              │
              ▼
┌──────────────────────────────────┐
│   Tiny Model (Recursive TRM)     │
│   With Recursive Memory           │
│   Learns:                         │
│   - Cross-asset mapping           │
│   - Weekly drift                  │
│   - Macro regime classification   │
└─────────────┬────────────────────┘
              │
              ▼
┌───────────────────────────────────┐
│      Signal Generator             │
│ Outputs:                          │
│  - RiskOn / RiskOff               │
│  - USD directional bias           │
│  - Gold/Silver bias               │
│  - NQ/ES/YM weekly bias           │
│  - Cross-pair rotation warnings   │
└───────────────────────────────────┘
```

## Components

### 1. Feature Extraction Layer (`feature_extraction.py`)

Converts raw bond yields into meaningful features:
- **Rate changes**: Δ in basis points for each tenor
- **Velocity**: Acceleration of rate changes
- **Curve features**: 2s10s, 5s10s spreads and changes
- **Volatility regime**: MOVE index levels and changes
- **Derived metrics**: Front-end/long-end pressure, curve momentum

### 2. Auto-Labeling Engine (`auto_labeling.py`)

Rule-based labeling system that identifies:

**Curve Patterns:**
- BearSteepening / BearFlattening
- BullSteepening / BullFlattening

**Rate Movements:**
- FrontEndSpike / FrontEndDive
- LongEndSpike / LongEndDive
- IntermediateDriftUp / IntermediateDriftDown

**Real Yields:**
- RealYieldUp / RealYieldDown

**Cross-Asset Implications:**
- USDImpulseUp / USDImpulseDown
- EquityRiskOn / EquityRiskOff
- GoldDirectionalUp / GoldDirectionalDown

### 3. Tiny Recursive Model (`models/bond_trm.py`)

Lightweight neural network (~200K parameters) with:
- Multi-head self-attention for temporal dependencies
- Recursive reasoning cycles (H_cycles × L_cycles)
- SwiGLU activation functions
- RMS normalization

**Model Parameters:**
- Hidden size: 128
- Layers: 2
- Heads: 4
- H_cycles: 3 (high-level reasoning)
- L_cycles: 4 (low-level reasoning)

### 4. Signal Generator (`signal_generator.py`)

Interprets model outputs to generate trading signals for:

**FX:**
- DXY (US Dollar Index)
- USDJPY
- EURUSD
- GBPUSD

**Metals:**
- Gold
- Silver

**Indices:**
- SPX (S&P 500)
- NDX (Nasdaq 100)
- DJI (Dow Jones)

Each signal includes:
- Direction: STRONG_UP, UP, NEUTRAL, DOWN, STRONG_DOWN
- Confidence: 0.0 to 1.0
- Rationale: Explanations for the signal

## Example Scenario

**Input:**
```python
Bond Move:
- UST2Y +6bps
- UST5Y +4bps
- UST10Y +3bps
- Curve: Bear Flattening
- MOVE rising (+5pts)
```

**Auto-Labels:**
- FrontEndSpike ✓
- BearFlattening ✓
- USDImpulseUp ✓
- EquityRiskOff ✓
- GoldDirectionalDown ✓

**Signal Output:**
```
NextDayExpectedBias:
- DXY:    UP (Front-end spike indicates USD strength)
- USDJPY: UP (USD strength drives USDJPY higher)
- ES/NQ:  DOWN (Risk-off pressure on equities)
- Gold:   DOWN (Rising real yields pressure gold)
```

## Usage

### Basic Usage

```python
from bond_market_engine.pipeline import BondMarketPipeline
from bond_market_engine.feature_extraction import BondData

# Initialize pipeline
pipeline = BondMarketPipeline()

# Create bond data
bond_data = BondData(
    timestamp="2025-11-14T10:00:00",
    ust_2y=4.50,
    ust_5y=4.30,
    ust_10y=4.45,
    move_index=115.0
)

# Process through pipeline
result = pipeline.process_single(bond_data)

# Access results
print(result['signals'])  # Trading signals
print(result['market_condition'].labels)  # Auto-labels
print(result['features'])  # Extracted features
```

### Running the Example

```bash
cd /home/user/TinyRecursiveModels
python -m bond_market_engine.example_usage
```

### Training on Custom Data

```python
from bond_market_engine.pipeline import BondMarketPipeline

pipeline = BondMarketPipeline()

# Prepare your bond data sequence
bond_data_sequence = [...]  # List of BondData objects

# Train the model
history = pipeline.train_on_sequence(
    bond_data_sequence,
    num_epochs=100,
    learning_rate=1e-3
)

# Save trained model
pipeline.save_model('bond_trm_checkpoint.pt')
```

## Key Features

✅ **Tiny Model**: ~200K parameters (vs billions in LLMs)
✅ **Recursive Reasoning**: Iterative refinement of predictions
✅ **Interpretable**: Rule-based labels + explainable signals
✅ **Cross-Asset**: Learns bond → FX/equity/metals relationships
✅ **Fast Inference**: Millisecond-level prediction time
✅ **Self-Contained**: No external APIs or large model dependencies

## Model Architecture Details

The Bond TRM uses a simplified version of the Tiny Recursive Model architecture:

1. **Input Embedding**: Features → Hidden dimension (128)
2. **Positional Encoding**: Temporal context awareness
3. **Recursive Reasoning**:
   - L-level: Low-level feature processing
   - H-level: High-level pattern recognition
   - Cycles: 3 × 4 = 12 total reasoning iterations
4. **Multi-Head Output**:
   - Label prediction (20 dimensions)
   - Signal prediction (10 dimensions)
   - Regime classification (4 classes)

## Label Catalog

| Category | Labels |
|----------|--------|
| **Curve Shape** | BearSteepening, BearFlattening, BullSteepening, BullFlattening |
| **Rate Movements** | FrontEndSpike, FrontEndDive, LongEndSpike, LongEndDive |
| **Drift** | IntermediateDriftUp, IntermediateDriftDown |
| **Real Yields** | RealYieldUp, RealYieldDown |
| **USD** | USDImpulseUp, USDImpulseDown |
| **Equities** | EquityRiskOn, EquityRiskOff |
| **Metals** | GoldDirectionalUp, GoldDirectionalDown |
| **Volatility** | VolRegimeShiftUp, VolRegimeShiftDown |

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy

## Future Enhancements

- [ ] Real-time data integration (Bloomberg, Refinitiv)
- [ ] Multi-currency bond markets (Bunds, JGBs, Gilts)
- [ ] Volatility surface analysis
- [ ] Option flow integration
- [ ] Backtesting framework
- [ ] Live trading integration

## Citation

This work builds upon the Tiny Recursive Model (TRM) architecture:

```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
    title={Less is More: Recursive Reasoning with Tiny Networks},
    author={Alexia Jolicoeur-Martineau},
    year={2025},
    eprint={2510.04871},
    archivePrefix={arXiv},
}
```

## License

Same as parent repository (TinyRecursiveModels).
