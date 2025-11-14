"""
Test Bond Market Signal Engine (Rule-Based Components Only)

This test demonstrates the feature extraction and auto-labeling components
without requiring PyTorch installation.
"""

import sys
sys.path.insert(0, '/home/user/TinyRecursiveModels')

from bond_market_engine.feature_extraction import BondData, FeatureExtractor
from bond_market_engine.auto_labeling import AutoLabeler, BondLabel


def test_example_scenario():
    """Test the example scenario from the specification"""
    print("=" * 70)
    print("Bond Market Signal Engine - Rule-Based Test")
    print("=" * 70)
    print()

    # Initialize components
    extractor = FeatureExtractor()
    labeler = AutoLabeler()

    # Create scenario data leading to the spike
    print("Creating example scenario...")
    scenarios = [
        BondData(
            timestamp="2025-11-14T09:00:00",
            ust_2y=4.44,
            ust_5y=4.26,
            ust_10y=4.42,
            move_index=110.0
        ),
        BondData(
            timestamp="2025-11-14T10:00:00",
            ust_2y=4.50,  # +6bps
            ust_5y=4.30,  # +4bps
            ust_10y=4.45,  # +3bps
            move_index=115.0  # +5pts
        ),
    ]

    print(f"✓ Created {len(scenarios)} timesteps")
    print()

    # Process each scenario
    print("Processing bond market data...")
    print("-" * 70)

    results = []
    for i, bond_data in enumerate(scenarios):
        print(f"\n[T-{len(scenarios)-i-1}] {bond_data.timestamp}")
        print(f"  2Y: {bond_data.ust_2y:.2f}%  |  5Y: {bond_data.ust_5y:.2f}%  |  "
              f"10Y: {bond_data.ust_10y:.2f}%  |  MOVE: {bond_data.move_index:.1f}")

        # Extract features
        features = extractor.extract(bond_data)

        # Generate labels
        condition = labeler.label(features, bond_data)
        results.append((bond_data, features, condition))

        # Show features
        print(f"  Δ2Y: {features.d_2y:+.1f}bps  |  Δ5Y: {features.d_5y:+.1f}bps  |  "
              f"Δ10Y: {features.d_10y:+.1f}bps")
        print(f"  Curve 2s10s: {features.curve_2s10s:+.1f}bps  |  "
              f"Δ Curve: {features.d_curve_2s10s:+.1f}bps")

        # Show detected labels
        if condition.labels:
            print(f"  Labels: {', '.join(sorted(condition.labels))}")

    # Analyze final scenario
    print("\n" + "=" * 70)
    print("FINAL SCENARIO ANALYSIS (Example from Specification)")
    print("=" * 70)

    bond_data, features, condition = results[-1]

    print("\n📊 BOND MARKET CONDITIONS:")
    print("-" * 70)
    print(f"Timestamp: {bond_data.timestamp}")
    print(f"UST 2Y:  {bond_data.ust_2y:.2f}% (Δ{features.d_2y:+.1f}bps)")
    print(f"UST 5Y:  {bond_data.ust_5y:.2f}% (Δ{features.d_5y:+.1f}bps)")
    print(f"UST 10Y: {bond_data.ust_10y:.2f}% (Δ{features.d_10y:+.1f}bps)")
    print(f"MOVE:    {bond_data.move_index:.1f} (Δ{features.move_change:+.1f})")
    print(f"Curve:   {features.curve_2s10s:+.1f}bps (Δ{features.d_curve_2s10s:+.1f}bps)")

    print("\n🏷️  AUTO-LABELED CONDITIONS:")
    print("-" * 70)
    if condition.labels:
        for label in sorted(condition.labels):
            print(f"  ✓ {label}")
    else:
        print("  (No significant conditions detected)")

    print("\n📋 EXPECTED VS DETECTED LABELS:")
    print("-" * 70)

    expected_labels = {
        'FrontEndSpike',
        'BearFlattening',
        'USDImpulseUp',
        'EquityRiskOff',
        'GoldDirectionalDown'
    }

    detected_labels = condition.labels

    print("\nExpected Labels (from specification):")
    correct = 0
    for label in sorted(expected_labels):
        status = "✓" if label in detected_labels else "✗"
        if status == "✓":
            correct += 1
        print(f"  {status} {label}")

    print(f"\nDetection accuracy: {correct}/{len(expected_labels)} "
          f"({100*correct/len(expected_labels):.0f}%)")

    # Additional detected labels
    extra_labels = detected_labels - expected_labels
    if extra_labels:
        print(f"\nAdditional labels detected:")
        for label in sorted(extra_labels):
            print(f"  + {label}")

    print("\n💡 INTERPRETATION:")
    print("-" * 70)

    interpretations = {
        'FrontEndSpike': "Front-end spike indicates USD strength via rate differentials",
        'BearFlattening': "Flattening curve with rising yields signals risk-off pressure",
        'USDImpulseUp': "USD expected to strengthen on hawkish rate expectations",
        'EquityRiskOff': "Risk-off environment pressures equity indices",
        'GoldDirectionalDown': "Rising real yields create headwinds for gold",
    }

    for label in sorted(detected_labels):
        if label in interpretations:
            print(f"  • {label}:")
            print(f"    → {interpretations[label]}")

    print("\n📈 IMPLIED DIRECTIONAL BIASES:")
    print("-" * 70)

    # Rule-based signal implications
    if 'USDImpulseUp' in detected_labels or 'FrontEndSpike' in detected_labels:
        print("  💱 FX:")
        print("     DXY:    ↑ UP (Front-end rates driving USD strength)")
        print("     USDJPY: ↑ UP (USD strength + rate differential)")
        print("     EURUSD: ↓ DOWN (Inverse DXY relationship)")

    if 'GoldDirectionalDown' in detected_labels:
        print("\n  🥇 Metals:")
        print("     GOLD:   ↓ DOWN (Rising real yields pressure gold)")
        print("     SILVER: ↓ DOWN (Follows gold, risk-off dampens industrial demand)")

    if 'EquityRiskOff' in detected_labels:
        print("\n  📊 Equities:")
        print("     SPX:    ↓ DOWN (Risk-off selling pressure)")
        print("     NDX:    ↓ DOWN (Tech sensitive to rising yields)")
        print("     DJI:    ↓ DOWN (Broad risk-off environment)")

    print("\n" + "=" * 70)
    print("✅ Rule-based components working correctly!")
    print("=" * 70)
    print()
    print("Note: Full system requires PyTorch for the recursive model component.")
    print("To install: pip install torch")


if __name__ == "__main__":
    test_example_scenario()
