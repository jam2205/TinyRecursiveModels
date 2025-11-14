"""
Feature Extraction Layer for Bond Market Data

This module extracts meaningful features from raw bond yield data:
- Rate changes (in basis points)
- Velocity of change (acceleration)
- Curve slope deltas
- Volatility regime indicators (MOVE index)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


@dataclass
class BondData:
    """Raw bond market data"""
    timestamp: str
    ust_2y: float  # 2-year Treasury yield
    ust_5y: float  # 5-year Treasury yield
    ust_10y: float  # 10-year Treasury yield
    ust_30y: Optional[float] = None  # 30-year Treasury yield
    move_index: Optional[float] = None  # MOVE volatility index


@dataclass
class BondFeatures:
    """Extracted features from bond data"""
    # Rate changes (basis points)
    d_2y: float
    d_5y: float
    d_10y: float
    d_30y: Optional[float] = None

    # Velocity (change in rate of change)
    v_2y: float = 0.0
    v_5y: float = 0.0
    v_10y: float = 0.0

    # Curve features
    curve_2s10s: float = 0.0  # 2Y-10Y spread
    curve_5s10s: float = 0.0  # 5Y-10Y spread
    d_curve_2s10s: float = 0.0  # Change in 2s10s
    d_curve_5s10s: float = 0.0  # Change in 5s10s

    # Volatility regime
    move_level: Optional[float] = None
    move_change: Optional[float] = None
    vol_regime: str = "NORMAL"  # LOW, NORMAL, HIGH, EXTREME

    # Derived metrics
    front_end_pressure: float = 0.0  # Relative 2Y strength
    long_end_pressure: float = 0.0   # Relative 10Y strength
    curve_momentum: float = 0.0      # Rate of curve change


class FeatureExtractor:
    """Extracts features from bond market data with memory of previous states"""

    def __init__(self, lookback_window: int = 5):
        self.lookback_window = lookback_window
        self.history: List[BondData] = []
        self.feature_history: List[BondFeatures] = []

    def reset(self):
        """Reset the feature extractor state"""
        self.history.clear()
        self.feature_history.clear()

    def _calculate_rate_changes(self, current: BondData, previous: BondData) -> Dict[str, float]:
        """Calculate rate changes in basis points"""
        return {
            'd_2y': (current.ust_2y - previous.ust_2y) * 100,  # Convert to bps
            'd_5y': (current.ust_5y - previous.ust_5y) * 100,
            'd_10y': (current.ust_10y - previous.ust_10y) * 100,
            'd_30y': (current.ust_30y - previous.ust_30y) * 100 if current.ust_30y and previous.ust_30y else None,
        }

    def _calculate_velocity(self, current_changes: Dict[str, float],
                           previous_features: Optional[BondFeatures]) -> Dict[str, float]:
        """Calculate velocity (acceleration) of rate changes"""
        if previous_features is None:
            return {'v_2y': 0.0, 'v_5y': 0.0, 'v_10y': 0.0}

        return {
            'v_2y': current_changes['d_2y'] - previous_features.d_2y,
            'v_5y': current_changes['d_5y'] - previous_features.d_5y,
            'v_10y': current_changes['d_10y'] - previous_features.d_10y,
        }

    def _calculate_curve_features(self, current: BondData, previous: BondData) -> Dict[str, float]:
        """Calculate yield curve slope and changes"""
        # Current curve spreads
        curve_2s10s = current.ust_10y - current.ust_2y
        curve_5s10s = current.ust_10y - current.ust_5y

        # Previous curve spreads
        prev_curve_2s10s = previous.ust_10y - previous.ust_2y
        prev_curve_5s10s = previous.ust_10y - previous.ust_5y

        # Changes in curve
        d_curve_2s10s = (curve_2s10s - prev_curve_2s10s) * 100  # bps
        d_curve_5s10s = (curve_5s10s - prev_curve_5s10s) * 100

        return {
            'curve_2s10s': curve_2s10s * 100,  # in bps
            'curve_5s10s': curve_5s10s * 100,
            'd_curve_2s10s': d_curve_2s10s,
            'd_curve_5s10s': d_curve_5s10s,
        }

    def _determine_vol_regime(self, move_level: Optional[float]) -> str:
        """Determine volatility regime based on MOVE index"""
        if move_level is None:
            return "NORMAL"

        if move_level < 80:
            return "LOW"
        elif move_level < 110:
            return "NORMAL"
        elif move_level < 150:
            return "HIGH"
        else:
            return "EXTREME"

    def _calculate_derived_metrics(self, rate_changes: Dict[str, float],
                                   curve_features: Dict[str, float]) -> Dict[str, float]:
        """Calculate derived pressure and momentum metrics"""
        # Front-end pressure: how much is 2Y moving relative to 10Y
        total_move = abs(rate_changes['d_2y']) + abs(rate_changes['d_10y'])
        if total_move > 0:
            front_end_pressure = rate_changes['d_2y'] / total_move
            long_end_pressure = rate_changes['d_10y'] / total_move
        else:
            front_end_pressure = 0.0
            long_end_pressure = 0.0

        # Curve momentum: rate of curve change
        curve_momentum = curve_features['d_curve_2s10s']

        return {
            'front_end_pressure': front_end_pressure,
            'long_end_pressure': long_end_pressure,
            'curve_momentum': curve_momentum,
        }

    def extract(self, bond_data: BondData) -> BondFeatures:
        """Extract features from current bond data"""
        # Add to history
        self.history.append(bond_data)
        if len(self.history) > self.lookback_window:
            self.history.pop(0)

        # Need at least 2 data points for changes
        if len(self.history) < 2:
            # Return zero features for first data point
            features = BondFeatures(
                d_2y=0.0, d_5y=0.0, d_10y=0.0,
                vol_regime=self._determine_vol_regime(bond_data.move_index),
                move_level=bond_data.move_index,
            )
            self.feature_history.append(features)
            return features

        current = self.history[-1]
        previous = self.history[-2]
        previous_features = self.feature_history[-1] if self.feature_history else None

        # Calculate all features
        rate_changes = self._calculate_rate_changes(current, previous)
        velocity = self._calculate_velocity(rate_changes, previous_features)
        curve_features = self._calculate_curve_features(current, previous)
        derived_metrics = self._calculate_derived_metrics(rate_changes, curve_features)

        # MOVE index features
        move_change = None
        if current.move_index is not None and previous.move_index is not None:
            move_change = current.move_index - previous.move_index

        # Create feature object
        features = BondFeatures(
            d_2y=rate_changes['d_2y'],
            d_5y=rate_changes['d_5y'],
            d_10y=rate_changes['d_10y'],
            d_30y=rate_changes['d_30y'],
            v_2y=velocity['v_2y'],
            v_5y=velocity['v_5y'],
            v_10y=velocity['v_10y'],
            curve_2s10s=curve_features['curve_2s10s'],
            curve_5s10s=curve_features['curve_5s10s'],
            d_curve_2s10s=curve_features['d_curve_2s10s'],
            d_curve_5s10s=curve_features['d_curve_5s10s'],
            move_level=current.move_index,
            move_change=move_change,
            vol_regime=self._determine_vol_regime(current.move_index),
            front_end_pressure=derived_metrics['front_end_pressure'],
            long_end_pressure=derived_metrics['long_end_pressure'],
            curve_momentum=derived_metrics['curve_momentum'],
        )

        self.feature_history.append(features)
        if len(self.feature_history) > self.lookback_window:
            self.feature_history.pop(0)

        return features

    def get_feature_vector(self, features: BondFeatures) -> np.ndarray:
        """Convert features to a normalized vector for ML model"""
        vector = np.array([
            features.d_2y / 10.0,  # Normalize to typical range
            features.d_5y / 10.0,
            features.d_10y / 10.0,
            features.v_2y / 5.0,
            features.v_5y / 5.0,
            features.v_10y / 5.0,
            features.curve_2s10s / 100.0,
            features.d_curve_2s10s / 10.0,
            features.front_end_pressure,
            features.long_end_pressure,
            features.curve_momentum / 10.0,
            (features.move_level or 100.0) / 150.0,  # Normalize MOVE
            (features.move_change or 0.0) / 20.0,
        ])
        return vector.astype(np.float32)
