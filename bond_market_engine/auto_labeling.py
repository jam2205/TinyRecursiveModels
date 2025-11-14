"""
Auto-Labeling Engine for Bond Market Signals

This module implements rule-based labeling of bond market conditions
based on feature patterns. Labels are used to train the tiny recursive model.
"""

from typing import List, Set, Dict
from dataclasses import dataclass
from enum import Enum
from bond_market_engine.feature_extraction import BondFeatures, BondData


class BondLabel(Enum):
    """Enumeration of bond market labels"""
    # Curve shape changes
    BEAR_STEEPENING = "BearSteepening"      # Yields up, curve steepens
    BEAR_FLATTENING = "BearFlattening"      # Yields up, curve flattens
    BULL_STEEPENING = "BullSteepening"      # Yields down, curve steepens
    BULL_FLATTENING = "BullFlattening"      # Yields down, curve flattens

    # Rate movement patterns
    FRONT_END_SPIKE = "FrontEndSpike"       # 2Y moves more than 10Y (up)
    FRONT_END_DIVE = "FrontEndDive"         # 2Y moves more than 10Y (down)
    LONG_END_SPIKE = "LongEndSpike"         # 10Y moves more than 2Y (up)
    LONG_END_DIVE = "LongEndDive"           # 10Y moves more than 2Y (down)

    # Intermediate drift
    INTERMEDIATE_DRIFT_UP = "IntermediateDriftUp"      # 5Y leading higher
    INTERMEDIATE_DRIFT_DOWN = "IntermediateDriftDown"  # 5Y leading lower

    # Real yield movements
    REAL_YIELD_UP = "RealYieldUp"           # Yields rising broadly
    REAL_YIELD_DOWN = "RealYieldDown"       # Yields falling broadly

    # Cross-asset implications
    USD_IMPULSE_UP = "USDImpulseUp"         # Front-end spike -> USD strength
    USD_IMPULSE_DOWN = "USDImpulseDown"     # Front-end dive -> USD weakness
    EQUITY_RISK_ON = "EquityRiskOn"         # Yields down, curve steepens
    EQUITY_RISK_OFF = "EquityRiskOff"       # Yields up, curve flattens
    GOLD_DIRECTIONAL_UP = "GoldDirectionalUp"     # Falling real yields
    GOLD_DIRECTIONAL_DOWN = "GoldDirectionalDown" # Rising real yields

    # Volatility regime
    VOL_REGIME_SHIFT_UP = "VolRegimeShiftUp"       # MOVE spiking
    VOL_REGIME_SHIFT_DOWN = "VolRegimeShiftDown"   # MOVE declining


@dataclass
class MarketCondition:
    """Complete market condition with labels and raw data"""
    timestamp: str
    features: BondFeatures
    labels: Set[str]
    raw_data: BondData


class AutoLabeler:
    """Rule-based labeling engine for bond market conditions"""

    def __init__(self,
                 spike_threshold: float = 3.0,      # bps threshold for "spike"
                 drift_threshold: float = 2.0,      # bps threshold for "drift"
                 curve_threshold: float = 2.0,      # bps threshold for curve change
                 move_threshold: float = 5.0):      # threshold for MOVE change
        self.spike_threshold = spike_threshold
        self.drift_threshold = drift_threshold
        self.curve_threshold = curve_threshold
        self.move_threshold = move_threshold

    def label(self, features: BondFeatures, raw_data: BondData) -> MarketCondition:
        """
        Generate labels for a given set of bond features

        Args:
            features: Extracted bond market features
            raw_data: Raw bond data for timestamp

        Returns:
            MarketCondition with assigned labels
        """
        labels: Set[str] = set()

        # Curve shape analysis
        labels.update(self._label_curve_shape(features))

        # Rate movement patterns
        labels.update(self._label_rate_movements(features))

        # Drift patterns
        labels.update(self._label_drift_patterns(features))

        # Real yield analysis
        labels.update(self._label_real_yields(features))

        # Cross-asset implications
        labels.update(self._label_cross_asset(features, labels))

        # Volatility regime
        labels.update(self._label_volatility(features))

        return MarketCondition(
            timestamp=raw_data.timestamp,
            features=features,
            labels=labels,
            raw_data=raw_data
        )

    def _label_curve_shape(self, features: BondFeatures) -> Set[str]:
        """Label curve shape changes (steepening/flattening + bull/bear)"""
        labels = set()

        # Determine if yields are generally rising or falling
        avg_change = (features.d_2y + features.d_10y) / 2
        is_bear = avg_change > 0  # Yields rising
        is_bull = avg_change < 0  # Yields falling

        # Determine if curve is steepening or flattening
        is_steepening = features.d_curve_2s10s > self.curve_threshold
        is_flattening = features.d_curve_2s10s < -self.curve_threshold

        if is_bear and is_steepening:
            labels.add(BondLabel.BEAR_STEEPENING.value)
        elif is_bear and is_flattening:
            labels.add(BondLabel.BEAR_FLATTENING.value)
        elif is_bull and is_steepening:
            labels.add(BondLabel.BULL_STEEPENING.value)
        elif is_bull and is_flattening:
            labels.add(BondLabel.BULL_FLATTENING.value)

        return labels

    def _label_rate_movements(self, features: BondFeatures) -> Set[str]:
        """Label front-end vs long-end movements"""
        labels = set()

        # Front-end spike/dive (2Y moving significantly)
        if abs(features.d_2y) > self.spike_threshold:
            if abs(features.d_2y) > abs(features.d_10y) * 1.3:  # 2Y moves 30% more
                if features.d_2y > 0:
                    labels.add(BondLabel.FRONT_END_SPIKE.value)
                else:
                    labels.add(BondLabel.FRONT_END_DIVE.value)

        # Long-end spike/dive (10Y moving significantly)
        if abs(features.d_10y) > self.spike_threshold:
            if abs(features.d_10y) > abs(features.d_2y) * 1.3:  # 10Y moves 30% more
                if features.d_10y > 0:
                    labels.add(BondLabel.LONG_END_SPIKE.value)
                else:
                    labels.add(BondLabel.LONG_END_DIVE.value)

        return labels

    def _label_drift_patterns(self, features: BondFeatures) -> Set[str]:
        """Label intermediate drift patterns (5Y leading)"""
        labels = set()

        if abs(features.d_5y) > self.drift_threshold:
            # Check if 5Y is leading (moving more than average of 2Y and 10Y)
            avg_2y_10y = (abs(features.d_2y) + abs(features.d_10y)) / 2
            if abs(features.d_5y) > avg_2y_10y * 1.2:  # 5Y moves 20% more
                if features.d_5y > 0:
                    labels.add(BondLabel.INTERMEDIATE_DRIFT_UP.value)
                else:
                    labels.add(BondLabel.INTERMEDIATE_DRIFT_DOWN.value)

        return labels

    def _label_real_yields(self, features: BondFeatures) -> Set[str]:
        """Label broad real yield movements"""
        labels = set()

        # Broad yield movement (all tenors moving together)
        avg_change = (features.d_2y + features.d_5y + features.d_10y) / 3

        if abs(avg_change) > self.drift_threshold:
            # Check if all moving in same direction (correlation)
            all_positive = features.d_2y > 0 and features.d_5y > 0 and features.d_10y > 0
            all_negative = features.d_2y < 0 and features.d_5y < 0 and features.d_10y < 0

            if all_positive:
                labels.add(BondLabel.REAL_YIELD_UP.value)
            elif all_negative:
                labels.add(BondLabel.REAL_YIELD_DOWN.value)

        return labels

    def _label_cross_asset(self, features: BondFeatures, existing_labels: Set[str]) -> Set[str]:
        """Label cross-asset implications based on bond movements"""
        labels = set()

        # USD implications (front-end movements drive USD)
        if BondLabel.FRONT_END_SPIKE.value in existing_labels:
            labels.add(BondLabel.USD_IMPULSE_UP.value)
        if BondLabel.FRONT_END_DIVE.value in existing_labels:
            labels.add(BondLabel.USD_IMPULSE_DOWN.value)

        # Equity risk-on/risk-off
        if BondLabel.BULL_STEEPENING.value in existing_labels:
            labels.add(BondLabel.EQUITY_RISK_ON.value)  # Yields down + steepening = risk-on
        if BondLabel.BEAR_FLATTENING.value in existing_labels:
            labels.add(BondLabel.EQUITY_RISK_OFF.value)  # Yields up + flattening = risk-off

        # Gold implications (real yields drive gold inversely)
        if BondLabel.REAL_YIELD_DOWN.value in existing_labels:
            labels.add(BondLabel.GOLD_DIRECTIONAL_UP.value)
        if BondLabel.REAL_YIELD_UP.value in existing_labels:
            labels.add(BondLabel.GOLD_DIRECTIONAL_DOWN.value)

        return labels

    def _label_volatility(self, features: BondFeatures) -> Set[str]:
        """Label volatility regime shifts"""
        labels = set()

        if features.move_change is not None:
            if features.move_change > self.move_threshold:
                labels.add(BondLabel.VOL_REGIME_SHIFT_UP.value)
            elif features.move_change < -self.move_threshold:
                labels.add(BondLabel.VOL_REGIME_SHIFT_DOWN.value)

        return labels

    def get_label_encoding(self, labels: Set[str]) -> Dict[str, int]:
        """
        Encode labels as binary features for ML model

        Returns:
            Dictionary mapping label names to 1 (present) or 0 (absent)
        """
        all_labels = [label.value for label in BondLabel]
        return {label: (1 if label in labels else 0) for label in all_labels}

    def get_label_vector(self, labels: Set[str]) -> List[int]:
        """
        Get a binary vector representation of labels

        Returns:
            List of 0s and 1s indicating presence of each label
        """
        encoding = self.get_label_encoding(labels)
        all_labels = [label.value for label in BondLabel]
        return [encoding[label] for label in all_labels]


def create_example_scenario() -> MarketCondition:
    """
    Create the example scenario from the system diagram:
    - UST2Y +6bps
    - UST5Y +4bps
    - Curve: Bear Flattening
    - MOVE rising
    """
    # Create raw data
    raw_data = BondData(
        timestamp="2025-11-14T10:00:00",
        ust_2y=4.50,  # Example current level
        ust_5y=4.30,
        ust_10y=4.45,
        move_index=115.0
    )

    # Create previous data for comparison
    prev_data = BondData(
        timestamp="2025-11-14T09:00:00",
        ust_2y=4.44,  # +6bps from here
        ust_5y=4.26,  # +4bps from here
        ust_10y=4.42,  # +3bps (less than front-end)
        move_index=110.0  # +5pts
    )

    # Calculate features manually for this example
    features = BondFeatures(
        d_2y=6.0,   # +6bps
        d_5y=4.0,   # +4bps
        d_10y=3.0,  # +3bps (implied)
        v_2y=0.0,
        v_5y=0.0,
        v_10y=0.0,
        curve_2s10s=(4.45 - 4.50) * 100,  # Current curve spread in bps
        curve_5s10s=(4.45 - 4.30) * 100,
        d_curve_2s10s=-3.0,  # Flattening (2Y up more than 10Y)
        d_curve_5s10s=-1.0,
        move_level=115.0,
        move_change=5.0,
        vol_regime="NORMAL",
        front_end_pressure=6.0 / (6.0 + 3.0),  # ~0.67
        long_end_pressure=3.0 / (6.0 + 3.0),   # ~0.33
        curve_momentum=-3.0,
    )

    # Label with AutoLabeler
    labeler = AutoLabeler()
    condition = labeler.label(features, raw_data)

    return condition
