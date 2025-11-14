"""
Tiny Recursive Model adapted for Bond Market Signals

This model uses recursive reasoning to learn cross-asset relationships
and macro regime classification from bond market data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import math


@dataclass
class BondTRMConfig:
    """Configuration for Bond Market TRM"""
    # Input/Output dimensions
    feature_dim: int = 13          # Number of input features
    label_dim: int = 20            # Number of output labels
    signal_dim: int = 10           # Number of output signals

    # Model architecture
    hidden_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    expansion: float = 2.0

    # Recursive reasoning parameters
    H_cycles: int = 3              # High-level reasoning cycles
    L_cycles: int = 4              # Low-level reasoning cycles

    # Memory and context
    context_window: int = 20       # How many timesteps to remember

    # Training
    dropout: float = 0.1
    rms_norm_eps: float = 1e-5
    forward_dtype: str = "float32"


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit activation"""
    def __init__(self, hidden_size: int, expansion: float = 2.0):
        super().__init__()
        expanded_size = int(hidden_size * expansion)
        self.gate = nn.Linear(hidden_size, expanded_size)
        self.up = nn.Linear(hidden_size, expanded_size)
        self.down = nn.Linear(expanded_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate(x))
        up = self.up(x)
        return self.down(gate * up)


class RecursiveBlock(nn.Module):
    """Single recursive reasoning block"""
    def __init__(self, config: BondTRMConfig):
        super().__init__()
        self.config = config

        # Self-attention for temporal dependencies
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )

        # Feed-forward network
        self.mlp = SwiGLU(config.hidden_size, config.expansion)

        # Normalization layers
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with residual
        attn_out, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)

        # Feed-forward with residual
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)

        return x


class RecursiveReasoningModule(nn.Module):
    """Multi-layer recursive reasoning module"""
    def __init__(self, config: BondTRMConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            RecursiveBlock(config) for _ in range(config.num_layers)
        ])

    def forward(self, x: torch.Tensor, input_injection: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Inject input
        x = x + input_injection

        # Apply recursive layers
        for layer in self.layers:
            x = layer(x, mask)

        return x


class BondTRM(nn.Module):
    """
    Tiny Recursive Model for Bond Market Signals

    Architecture:
    - Input: Bond features (rates, curves, volatility)
    - Recursive reasoning with H and L level cycles
    - Output: Market condition labels + directional signals
    """

    def __init__(self, config: BondTRMConfig):
        super().__init__()
        self.config = config
        self.forward_dtype = getattr(torch, config.forward_dtype)

        # Input embedding
        self.feature_embed = nn.Linear(config.feature_dim, config.hidden_size)
        self.embed_scale = math.sqrt(config.hidden_size)

        # Positional encoding for temporal context
        self.pos_encoding = nn.Parameter(
            torch.randn(1, config.context_window, config.hidden_size) * 0.02
        )

        # Recursive reasoning modules
        self.L_level = RecursiveReasoningModule(config)

        # Initial states for recursive reasoning
        self.H_init = nn.Parameter(torch.randn(config.hidden_size) * 0.02)
        self.L_init = nn.Parameter(torch.randn(config.hidden_size) * 0.02)

        # Output heads
        self.label_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.label_dim)
        )

        self.signal_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.signal_dim)
        )

        # Regime classification head
        self.regime_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, 4)  # 4 macro regimes
        )

    def _embed_features(self, features: torch.Tensor) -> torch.Tensor:
        """Embed input features with scaling"""
        # features: (batch, seq_len, feature_dim)
        embedded = self.feature_embed(features)

        # Add positional encoding
        seq_len = features.size(1)
        embedded = embedded + self.pos_encoding[:, :seq_len, :]

        # Scale
        return self.embed_scale * embedded

    def forward(self, features: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with recursive reasoning

        Args:
            features: (batch, seq_len, feature_dim) - Bond market features
            labels: (batch, seq_len, label_dim) - Optional labels for training

        Returns:
            Dictionary with:
                - label_logits: (batch, seq_len, label_dim)
                - signal_logits: (batch, seq_len, signal_dim)
                - regime_logits: (batch, seq_len, 4)
        """
        batch_size, seq_len, _ = features.shape

        # Embed input features
        input_embeddings = self._embed_features(features)

        # Initialize recursive states
        z_H = self.H_init.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
        z_L = self.L_init.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)

        # Recursive reasoning cycles
        # H_cycles - 1 without gradient (faster)
        with torch.no_grad():
            for _ in range(self.config.H_cycles - 1):
                for _ in range(self.config.L_cycles):
                    z_L = self.L_level(z_L, z_H + input_embeddings)
                z_H = self.L_level(z_H, z_L)

        # Final cycle with gradient
        for _ in range(self.config.L_cycles):
            z_L = self.L_level(z_L, z_H + input_embeddings)
        z_H = self.L_level(z_H, z_L)

        # Generate outputs
        label_logits = self.label_head(z_H)
        signal_logits = self.signal_head(z_H)
        regime_logits = self.regime_head(z_H)

        outputs = {
            'label_logits': label_logits,
            'signal_logits': signal_logits,
            'regime_logits': regime_logits,
            'hidden_state': z_H,
        }

        # Calculate loss if labels provided
        if labels is not None:
            label_loss = F.binary_cross_entropy_with_logits(
                label_logits.view(-1, self.config.label_dim),
                labels.view(-1, self.config.label_dim)
            )
            outputs['loss'] = label_loss

        return outputs

    def predict(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Make predictions without computing gradients

        Args:
            features: (batch, seq_len, feature_dim) or (seq_len, feature_dim)

        Returns:
            Dictionary with predictions
        """
        if features.dim() == 2:
            features = features.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            outputs = self.forward(features)

            # Apply activations
            predictions = {
                'labels': torch.sigmoid(outputs['label_logits']),
                'signals': torch.tanh(outputs['signal_logits']),
                'regime': torch.softmax(outputs['regime_logits'], dim=-1),
            }

        return predictions


def create_bond_trm(
    feature_dim: int = 13,
    label_dim: int = 20,
    signal_dim: int = 10,
    hidden_size: int = 128,
    **kwargs
) -> BondTRM:
    """
    Factory function to create a BondTRM model

    Args:
        feature_dim: Number of input features
        label_dim: Number of market condition labels
        signal_dim: Number of directional signals
        hidden_size: Hidden dimension size
        **kwargs: Additional config parameters

    Returns:
        Initialized BondTRM model
    """
    config = BondTRMConfig(
        feature_dim=feature_dim,
        label_dim=label_dim,
        signal_dim=signal_dim,
        hidden_size=hidden_size,
        **kwargs
    )

    model = BondTRM(config)

    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.5)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    model.apply(init_weights)

    return model
