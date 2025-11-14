"""
End-to-End Pipeline for Bond Market Signal Engine

This module orchestrates the complete flow:
Raw Data -> Features -> Labels -> Model -> Signals
"""

import torch
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

from bond_market_engine.feature_extraction import (
    BondData, BondFeatures, FeatureExtractor
)
from bond_market_engine.auto_labeling import (
    AutoLabeler, MarketCondition, BondLabel
)
from bond_market_engine.models.bond_trm import BondTRM, create_bond_trm
from bond_market_engine.signal_generator import SignalGenerator, SignalOutput


class BondMarketPipeline:
    """
    Complete pipeline for bond market signal generation

    Flow:
    1. Raw bond data -> Feature extraction
    2. Features -> Auto-labeling
    3. Features + Labels -> Tiny Recursive Model
    4. Model output -> Trading signals
    """

    def __init__(self,
                 model: Optional[BondTRM] = None,
                 feature_extractor: Optional[FeatureExtractor] = None,
                 auto_labeler: Optional[AutoLabeler] = None,
                 signal_generator: Optional[SignalGenerator] = None):
        # Initialize components
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.auto_labeler = auto_labeler or AutoLabeler()
        self.signal_generator = signal_generator or SignalGenerator()

        # Initialize or load model
        if model is None:
            self.model = create_bond_trm(
                feature_dim=13,
                label_dim=len(list(BondLabel)),
                signal_dim=10,
                hidden_size=128,
                num_layers=2,
                H_cycles=3,
                L_cycles=4
            )
        else:
            self.model = model

        self.model.eval()

    def reset(self):
        """Reset pipeline state"""
        self.feature_extractor.reset()

    def process_single(self, bond_data: BondData) -> Dict:
        """
        Process a single bond data point through the entire pipeline

        Args:
            bond_data: Raw bond market data

        Returns:
            Dictionary with features, labels, and signals
        """
        # 1. Extract features
        features = self.feature_extractor.extract(bond_data)

        # 2. Generate labels (for analysis/training)
        market_condition = self.auto_labeler.label(features, bond_data)

        # 3. Prepare features for model
        feature_vector = self.feature_extractor.get_feature_vector(features)
        feature_tensor = torch.from_numpy(feature_vector).unsqueeze(0).unsqueeze(0)

        # 4. Run model inference
        with torch.no_grad():
            model_output = self.model.predict(feature_tensor)

        # 5. Extract label probabilities
        label_probs = {}
        label_names = [label.value for label in BondLabel]
        label_values = model_output['labels'][0, -1, :].cpu().numpy()
        for name, value in zip(label_names, label_values):
            label_probs[name] = float(value)

        # 6. Generate trading signals
        signals = self.signal_generator.generate(
            model_output,
            label_probs,
            timestamp=bond_data.timestamp
        )

        return {
            'timestamp': bond_data.timestamp,
            'raw_data': bond_data,
            'features': features,
            'market_condition': market_condition,
            'label_probs': label_probs,
            'signals': signals,
            'model_output': model_output,
        }

    def process_batch(self, bond_data_list: List[BondData]) -> List[Dict]:
        """
        Process a batch of bond data sequentially

        Args:
            bond_data_list: List of raw bond market data

        Returns:
            List of processing results
        """
        results = []
        for bond_data in bond_data_list:
            result = self.process_single(bond_data)
            results.append(result)
        return results

    def train_on_sequence(self,
                         bond_data_list: List[BondData],
                         num_epochs: int = 100,
                         learning_rate: float = 1e-3) -> Dict:
        """
        Train the model on a sequence of labeled data

        Args:
            bond_data_list: List of raw bond market data
            num_epochs: Number of training epochs
            learning_rate: Learning rate

        Returns:
            Training history
        """
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        # Prepare training data
        feature_vectors = []
        label_vectors = []

        for bond_data in bond_data_list:
            features = self.feature_extractor.extract(bond_data)
            market_condition = self.auto_labeler.label(features, bond_data)

            feature_vector = self.feature_extractor.get_feature_vector(features)
            label_vector = self.auto_labeler.get_label_vector(market_condition.labels)

            feature_vectors.append(feature_vector)
            label_vectors.append(label_vector)

        # Convert to tensors
        features_tensor = torch.from_numpy(np.array(feature_vectors)).unsqueeze(0)
        labels_tensor = torch.from_numpy(np.array(label_vectors, dtype=np.float32)).unsqueeze(0)

        # Training loop
        history = {'losses': []}

        for epoch in range(num_epochs):
            optimizer.zero_grad()

            outputs = self.model(features_tensor, labels_tensor)
            loss = outputs['loss']

            loss.backward()
            optimizer.step()

            history['losses'].append(float(loss.item()))

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

        self.model.eval()
        return history

    def save_model(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.model.config.__dict__,
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()


def create_example_pipeline() -> BondMarketPipeline:
    """Create a pipeline instance for testing"""
    return BondMarketPipeline()
