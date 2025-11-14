"""
Example Usage of Bond Market Signal Engine

This script demonstrates the complete pipeline using the example scenario:
- UST2Y +6bps
- UST5Y +4bps
- UST10Y +3bps (implied)
- Curve: Bear Flattening
- MOVE rising

Expected outputs:
- Labels: FrontEndSpike, BearFlattening, USDImpulseUp, EquityRiskOff, GoldDirectionalDown
- NextDayExpectedBias: DXY Up, USDJPY Up, ES/NQ Down
"""

import torch
import numpy as np
from typing import List

from bond_market_engine.feature_extraction import BondData, FeatureExtractor
from bond_market_engine.auto_labeling import AutoLabeler, BondLabel
from bond_market_engine.pipeline import BondMarketPipeline
from bond_market_engine.signal_generator import SignalGenerator


def create_example_scenario() -> List[BondData]:
    """
    Create a realistic scenario with multiple timesteps leading to the example condition

    This gives the model context and allows recursive reasoning to work properly.
    """
    scenarios = [
        # T-5: Initial state (stable)
        BondData(
            timestamp="2025-11-14T08:00:00",
            ust_2y=4.40,
            ust_5y=4.22,
            ust_10y=4.39,
            move_index=105.0
        ),
        # T-4: Slight uptick
        BondData(
            timestamp="2025-11-14T08:30:00",
            ust_2y=4.41,
            ust_5y=4.23,
            ust_10y=4.40,
            move_index=106.0
        ),
        # T-3: Building momentum
        BondData(
            timestamp="2025-11-14T09:00:00",
            ust_2y=4.44,
            ust_5y=4.26,
            ust_10y=4.42,
            move_index=110.0
        ),
        # T-2: Acceleration
        BondData(
            timestamp="2025-11-14T09:30:00",
            ust_2y=4.47,
            ust_5y=4.28,
            ust_10y=4.43,
            move_index=112.0
        ),
        # T-1: Pre-spike
        BondData(
            timestamp="2025-11-14T09:45:00",
            ust_2y=4.48,
            ust_5y=4.29,
            ust_10y=4.44,
            move_index=113.0
        ),
        # T: THE EXAMPLE SCENARIO - Front-end spike
        BondData(
            timestamp="2025-11-14T10:00:00",
            ust_2y=4.50,  # +6bps from T-3
            ust_5y=4.30,  # +4bps from T-3
            ust_10y=4.45,  # +3bps from T-3 (bear flattening)
            move_index=115.0
        ),
    ]

    return scenarios


def run_example():
    """Run the complete example scenario"""
    print("=" * 70)
    print("Bond Market Signal Engine - Example Scenario")
    print("=" * 70)
    print()

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = BondMarketPipeline()
    print("✓ Pipeline initialized")
    print()

    # Create scenario data
    print("Creating example scenario...")
    scenario_data = create_example_scenario()
    print(f"✓ Created {len(scenario_data)} timesteps")
    print()

    # Process the sequence
    print("Processing bond market data through pipeline...")
    print("-" * 70)

    results = []
    for i, bond_data in enumerate(scenario_data):
        print(f"\n[T-{len(scenario_data)-i-1}] {bond_data.timestamp}")
        print(f"  2Y: {bond_data.ust_2y:.2f}%  |  5Y: {bond_data.ust_5y:.2f}%  |  "
              f"10Y: {bond_data.ust_10y:.2f}%  |  MOVE: {bond_data.move_index:.1f}")

        result = pipeline.process_single(bond_data)
        results.append(result)

        # Show features
        features = result['features']
        print(f"  Δ2Y: {features.d_2y:+.1f}bps  |  Δ5Y: {features.d_5y:+.1f}bps  |  "
              f"Δ10Y: {features.d_10y:+.1f}bps")
        print(f"  Curve 2s10s: {features.curve_2s10s:+.1f}bps  |  "
              f"Δ Curve: {features.d_curve_2s10s:+.1f}bps")

        # Show detected labels
        condition = result['market_condition']
        if condition.labels:
            print(f"  Labels: {', '.join(sorted(condition.labels))}")

    # Focus on the final timestep (the example scenario)
    print("\n" + "=" * 70)
    print("FINAL SCENARIO ANALYSIS (T)")
    print("=" * 70)

    final_result = results[-1]
    final_condition = final_result['market_condition']
    final_signals = final_result['signals']

    print("\n📊 BOND MARKET CONDITIONS:")
    print("-" * 70)
    bond_data = final_result['raw_data']
    print(f"Timestamp: {bond_data.timestamp}")
    print(f"UST 2Y:  {bond_data.ust_2y:.2f}% (Δ{final_result['features'].d_2y:+.1f}bps)")
    print(f"UST 5Y:  {bond_data.ust_5y:.2f}% (Δ{final_result['features'].d_5y:+.1f}bps)")
    print(f"UST 10Y: {bond_data.ust_10y:.2f}% (Δ{final_result['features'].d_10y:+.1f}bps)")
    print(f"MOVE:    {bond_data.move_index:.1f} (Δ{final_result['features'].move_change:+.1f})")
    print(f"Curve:   {final_result['features'].curve_2s10s:+.1f}bps "
          f"(Δ{final_result['features'].d_curve_2s10s:+.1f}bps)")

    print("\n🏷️  AUTO-LABELED CONDITIONS:")
    print("-" * 70)
    if final_condition.labels:
        for label in sorted(final_condition.labels):
            print(f"  ✓ {label}")
    else:
        print("  (No significant conditions detected)")

    print("\n📈 TRADING SIGNALS:")
    print("-" * 70)
    print(f"Risk Regime: {final_signals.risk_regime}")
    print()

    print("FX Markets:")
    for attr in ['dxy', 'usdjpy', 'eurusd']:
        signal = getattr(final_signals, attr)
        direction_emoji = "📈" if signal.direction.value > 0 else "📉" if signal.direction.value < 0 else "➡️"
        print(f"  {direction_emoji} {signal.asset:8s}: {signal.direction.name:12s} "
              f"(confidence: {signal.confidence:.2f})")
        for reason in signal.rationale[:2]:  # Show top 2 reasons
            print(f"      → {reason}")

    print()
    print("Precious Metals:")
    for attr in ['gold', 'silver']:
        signal = getattr(final_signals, attr)
        direction_emoji = "📈" if signal.direction.value > 0 else "📉" if signal.direction.value < 0 else "➡️"
        print(f"  {direction_emoji} {signal.asset:8s}: {signal.direction.name:12s} "
              f"(confidence: {signal.confidence:.2f})")
        for reason in signal.rationale[:2]:
            print(f"      → {reason}")

    print()
    print("Equity Indices:")
    for attr in ['spx', 'ndx', 'dji']:
        signal = getattr(final_signals, attr)
        direction_emoji = "📈" if signal.direction.value > 0 else "📉" if signal.direction.value < 0 else "➡️"
        print(f"  {direction_emoji} {signal.asset:8s}: {signal.direction.name:12s} "
              f"(confidence: {signal.confidence:.2f})")
        for reason in signal.rationale[:2]:
            print(f"      → {reason}")

    print("\n" + "=" * 70)
    print("EXPECTED VS ACTUAL")
    print("=" * 70)

    expected_labels = {
        'FrontEndSpike',
        'BearFlattening',
        'USDImpulseUp',
        'EquityRiskOff',
        'GoldDirectionalDown'
    }

    detected_labels = final_condition.labels

    print("\nExpected Labels:")
    for label in sorted(expected_labels):
        status = "✓" if label in detected_labels else "✗"
        print(f"  {status} {label}")

    print("\nExpected Directional Biases:")
    print(f"  DXY:    Expected UP    → Actual: {final_signals.dxy.direction.name}")
    print(f"  USDJPY: Expected UP    → Actual: {final_signals.usdjpy.direction.name}")
    print(f"  ES/NQ:  Expected DOWN  → Actual: {final_signals.spx.direction.name}/{final_signals.ndx.direction.name}")

    print("\n" + "=" * 70)
    print("✓ Example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    run_example()
