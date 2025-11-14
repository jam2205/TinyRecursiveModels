"""
Signal Generator for Cross-Asset Trading Signals

This module interprets the bond market model outputs and generates
actionable trading signals for various asset classes.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class AssetClass(Enum):
    """Asset class identifiers"""
    FX = "FX"
    METALS = "Metals"
    INDICES = "Indices"
    BONDS = "Bonds"


class SignalDirection(Enum):
    """Signal direction"""
    STRONG_UP = 2
    UP = 1
    NEUTRAL = 0
    DOWN = -1
    STRONG_DOWN = -2


@dataclass
class TradingSignal:
    """A single trading signal"""
    asset: str
    direction: SignalDirection
    confidence: float  # 0.0 to 1.0
    rationale: List[str]  # Reasons for the signal


@dataclass
class SignalOutput:
    """Complete signal output for all asset classes"""
    timestamp: str

    # FX signals
    dxy: TradingSignal  # US Dollar Index
    usdjpy: TradingSignal
    eurusd: TradingSignal
    gbpusd: TradingSignal

    # Metals signals
    gold: TradingSignal
    silver: TradingSignal

    # Equity indices
    spx: TradingSignal  # S&P 500
    ndx: TradingSignal  # Nasdaq 100
    dji: TradingSignal  # Dow Jones

    # Risk regime
    risk_regime: str  # RiskOn, RiskOff, Neutral, Rotation


class SignalGenerator:
    """
    Generates cross-asset trading signals from bond market model outputs

    The generator uses learned relationships between bond movements and
    other asset classes to produce directional biases.
    """

    def __init__(self,
                 confidence_threshold: float = 0.6,
                 strong_threshold: float = 0.8):
        self.confidence_threshold = confidence_threshold
        self.strong_threshold = strong_threshold

        # Signal output dimension mapping
        self.signal_indices = {
            'dxy': 0,
            'usdjpy': 1,
            'eurusd': 2,
            'gold': 3,
            'silver': 4,
            'spx': 5,
            'ndx': 6,
            'dji': 7,
            'risk_on': 8,
            'vol_regime': 9,
        }

    def generate(self,
                 model_output: Dict[str, torch.Tensor],
                 label_probs: Dict[str, float],
                 timestamp: str = "N/A") -> SignalOutput:
        """
        Generate trading signals from model outputs

        Args:
            model_output: Dictionary with 'signals', 'labels', 'regime' tensors
            label_probs: Dictionary of label probabilities
            timestamp: Timestamp for the signals

        Returns:
            SignalOutput with all trading signals
        """
        # Extract signal values (tanh outputs, range -1 to 1)
        signals = model_output['signals'].cpu().numpy().flatten()
        labels = label_probs

        # Generate individual signals
        dxy_signal = self._generate_fx_signal('DXY', signals, labels)
        usdjpy_signal = self._generate_fx_signal('USDJPY', signals, labels)
        eurusd_signal = self._generate_fx_signal('EURUSD', signals, labels)
        gbpusd_signal = self._generate_fx_signal('GBPUSD', signals, labels)

        gold_signal = self._generate_metals_signal('GOLD', signals, labels)
        silver_signal = self._generate_metals_signal('SILVER', signals, labels)

        spx_signal = self._generate_equity_signal('SPX', signals, labels)
        ndx_signal = self._generate_equity_signal('NDX', signals, labels)
        dji_signal = self._generate_equity_signal('DJI', signals, labels)

        # Determine risk regime
        risk_regime = self._determine_risk_regime(signals, labels)

        return SignalOutput(
            timestamp=timestamp,
            dxy=dxy_signal,
            usdjpy=usdjpy_signal,
            eurusd=eurusd_signal,
            gbpusd=gbpusd_signal,
            gold=gold_signal,
            silver=silver_signal,
            spx=spx_signal,
            ndx=ndx_signal,
            dji=dji_signal,
            risk_regime=risk_regime,
        )

    def _generate_fx_signal(self, pair: str, signals: np.ndarray,
                           labels: Dict[str, float]) -> TradingSignal:
        """Generate FX trading signal"""
        rationale = []

        if pair == 'DXY':
            # DXY driven by front-end rates
            signal_value = signals[self.signal_indices['dxy']]
            confidence = abs(signal_value)

            # Add rationale based on labels
            if labels.get('FrontEndSpike', 0) > 0.7:
                rationale.append("Front-end spike indicates USD strength")
                confidence = max(confidence, 0.8)
            if labels.get('USDImpulseUp', 0) > 0.7:
                rationale.append("USD impulse detected")
            if labels.get('BearFlattening', 0) > 0.7:
                rationale.append("Bear flattening supports USD bid")

            direction = self._value_to_direction(signal_value, confidence)

        elif pair == 'USDJPY':
            # USDJPY correlates with DXY and risk-off flows
            signal_value = signals[self.signal_indices['usdjpy']]
            confidence = abs(signal_value)

            if labels.get('USDImpulseUp', 0) > 0.7:
                rationale.append("USD strength drives USDJPY higher")
            if labels.get('EquityRiskOff', 0) > 0.7:
                rationale.append("Risk-off supports JPY safe haven (bearish USDJPY)")
                signal_value -= 0.2  # Adjust for JPY safe haven

            direction = self._value_to_direction(signal_value, confidence)

        elif pair == 'EURUSD':
            # EURUSD inverse of DXY
            signal_value = signals[self.signal_indices['eurusd']]
            confidence = abs(signal_value)

            if labels.get('USDImpulseUp', 0) > 0.7:
                rationale.append("USD strength pressures EURUSD lower")
            if labels.get('USDImpulseDown', 0) > 0.7:
                rationale.append("USD weakness supports EURUSD higher")

            direction = self._value_to_direction(signal_value, confidence)

        else:  # GBPUSD
            signal_value = signals[self.signal_indices['eurusd']] * 0.8  # Correlate with EUR
            confidence = abs(signal_value) * 0.9

            if labels.get('USDImpulseUp', 0) > 0.7:
                rationale.append("USD strength pressures GBPUSD lower")

            direction = self._value_to_direction(signal_value, confidence)

        if not rationale:
            rationale.append("Model-derived directional bias")

        return TradingSignal(
            asset=pair,
            direction=direction,
            confidence=float(confidence),
            rationale=rationale
        )

    def _generate_metals_signal(self, metal: str, signals: np.ndarray,
                                labels: Dict[str, float]) -> TradingSignal:
        """Generate precious metals signal"""
        rationale = []

        if metal == 'GOLD':
            signal_value = signals[self.signal_indices['gold']]
            confidence = abs(signal_value)

            # Gold moves inverse to real yields
            if labels.get('GoldDirectionalUp', 0) > 0.7:
                rationale.append("Falling real yields support gold")
                confidence = max(confidence, 0.75)
            if labels.get('GoldDirectionalDown', 0) > 0.7:
                rationale.append("Rising real yields pressure gold lower")
                confidence = max(confidence, 0.75)
            if labels.get('USDImpulseDown', 0) > 0.7:
                rationale.append("USD weakness supports gold")

            direction = self._value_to_direction(signal_value, confidence)

        else:  # SILVER
            # Silver follows gold but with more volatility
            signal_value = signals[self.signal_indices['silver']]
            confidence = abs(signal_value) * 0.85  # Slightly less confident

            if labels.get('GoldDirectionalUp', 0) > 0.7:
                rationale.append("Gold strength supports silver")
            if labels.get('EquityRiskOn', 0) > 0.7:
                rationale.append("Risk-on supports industrial demand for silver")

            direction = self._value_to_direction(signal_value, confidence)

        if not rationale:
            rationale.append("Model-derived directional bias")

        return TradingSignal(
            asset=metal,
            direction=direction,
            confidence=float(confidence),
            rationale=rationale
        )

    def _generate_equity_signal(self, index: str, signals: np.ndarray,
                               labels: Dict[str, float]) -> TradingSignal:
        """Generate equity index signal"""
        rationale = []

        if index == 'SPX':
            signal_value = signals[self.signal_indices['spx']]
            confidence = abs(signal_value)

            if labels.get('EquityRiskOn', 0) > 0.7:
                rationale.append("Bull steepening indicates risk-on environment")
                confidence = max(confidence, 0.75)
            if labels.get('EquityRiskOff', 0) > 0.7:
                rationale.append("Bear flattening signals risk-off pressure")
                signal_value = min(signal_value, -0.3)
                confidence = max(confidence, 0.75)

            direction = self._value_to_direction(signal_value, confidence)

        elif index == 'NDX':
            signal_value = signals[self.signal_indices['ndx']]
            confidence = abs(signal_value)

            # Nasdaq more sensitive to rates
            if labels.get('RealYieldUp', 0) > 0.7:
                rationale.append("Rising yields pressure tech valuations")
                signal_value -= 0.2
            if labels.get('EquityRiskOff', 0) > 0.7:
                rationale.append("Risk-off environment pressures growth stocks")

            direction = self._value_to_direction(signal_value, confidence)

        else:  # DJI
            signal_value = signals[self.signal_indices['dji']]
            confidence = abs(signal_value) * 0.9  # Dow less liquid

            if labels.get('EquityRiskOff', 0) > 0.7:
                rationale.append("Risk-off pressure on equities")

            direction = self._value_to_direction(signal_value, confidence)

        if not rationale:
            rationale.append("Model-derived directional bias")

        return TradingSignal(
            asset=index,
            direction=direction,
            confidence=float(confidence),
            rationale=rationale
        )

    def _determine_risk_regime(self, signals: np.ndarray,
                               labels: Dict[str, float]) -> str:
        """Determine overall risk regime"""
        risk_on_score = signals[self.signal_indices['risk_on']]

        # Check labels for regime hints
        if labels.get('EquityRiskOn', 0) > 0.7:
            return "RiskOn"
        if labels.get('EquityRiskOff', 0) > 0.7:
            return "RiskOff"

        # Use model signal
        if risk_on_score > 0.3:
            return "RiskOn"
        elif risk_on_score < -0.3:
            return "RiskOff"
        else:
            return "Neutral"

    def _value_to_direction(self, value: float, confidence: float) -> SignalDirection:
        """Convert continuous value to discrete direction"""
        if confidence < self.confidence_threshold:
            return SignalDirection.NEUTRAL

        if value > 0:
            if confidence >= self.strong_threshold:
                return SignalDirection.STRONG_UP
            else:
                return SignalDirection.UP
        else:
            if confidence >= self.strong_threshold:
                return SignalDirection.STRONG_DOWN
            else:
                return SignalDirection.DOWN

    def format_signal_output(self, signal_output: SignalOutput) -> str:
        """Format signal output as human-readable text"""
        lines = []
        lines.append(f"=== Bond Market Signal Engine ===")
        lines.append(f"Timestamp: {signal_output.timestamp}")
        lines.append(f"Risk Regime: {signal_output.risk_regime}")
        lines.append("")

        lines.append("FX Signals:")
        for attr in ['dxy', 'usdjpy', 'eurusd', 'gbpusd']:
            signal = getattr(signal_output, attr)
            lines.append(f"  {signal.asset}: {signal.direction.name} "
                        f"(confidence: {signal.confidence:.2f})")
            for reason in signal.rationale:
                lines.append(f"    - {reason}")

        lines.append("")
        lines.append("Metals Signals:")
        for attr in ['gold', 'silver']:
            signal = getattr(signal_output, attr)
            lines.append(f"  {signal.asset}: {signal.direction.name} "
                        f"(confidence: {signal.confidence:.2f})")
            for reason in signal.rationale:
                lines.append(f"    - {reason}")

        lines.append("")
        lines.append("Equity Indices:")
        for attr in ['spx', 'ndx', 'dji']:
            signal = getattr(signal_output, attr)
            lines.append(f"  {signal.asset}: {signal.direction.name} "
                        f"(confidence: {signal.confidence:.2f})")
            for reason in signal.rationale:
                lines.append(f"    - {reason}")

        return "\n".join(lines)
