"""
Transformer-based networks for Actor, Judge, and Meta-judge with attention extraction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer (batch_first style)"""
    
    def __init__(self, d_model: int, max_len: int = 100):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x


class TransformerEncoderWithAttention(nn.Module):
    """
    Custom Transformer Encoder that extracts self-attention weights from each layer.
    """
    def __init__(self, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super(TransformerEncoderWithAttention, self).__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'self_attn': nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True),
                'norm1': nn.LayerNorm(d_model),
                'ff': nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.ReLU(),
                    nn.Linear(d_model * 4, d_model)
                ),
                'norm2': nn.LayerNorm(d_model),
                'dropout': nn.Dropout(dropout)
            }) for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor, need_weights: bool = True) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x shape: (batch_size, seq_len, d_model)
        all_attn_weights = []
        for layer in self.layers:
            # Self attention
            attn_out, attn_weights = layer['self_attn'](x, x, x, need_weights=need_weights)
            x = layer['norm1'](x + layer['dropout'](attn_out))
            
            # Feed forward
            ff_out = layer['ff'](x)
            x = layer['norm2'](x + layer['dropout'](ff_out))
            
            if need_weights and attn_weights is not None:
                all_attn_weights.append(attn_weights)
                
        return x, all_attn_weights


class ActorNetwork(nn.Module):
    """
    Transformer-based Actor network for trading decisions.
    Extracts and returns attention weights.
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2, n_actions: int = 3):
        super(ActorNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        self.transformer = TransformerEncoderWithAttention(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=0.1
        )
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_actions)
        )
        
        # Value head (for PPO)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim) or (lookback, input_dim)
        
        Returns:
            action_logits: (batch_size, n_actions)
            value: (batch_size, 1)
            attn_weights: List of attention maps for each layer
        """
        # Handle different input shapes
        if len(x.shape) == 2:
            x = x.unsqueeze(0)  # Add batch dimension
        
        # Project input
        x = self.input_proj(x)  # (batch_size, lookback, d_model)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x, attn_weights = self.transformer(x)
        
        # Use last timestep for decision
        last_step = x[:, -1, :]  # (batch_size, d_model)
        
        # Get action logits and value
        action_logits = self.policy_head(last_step)
        value = self.value_head(last_step)
        
        return action_logits, value, attn_weights


class JudgeNetwork(nn.Module):
    """
    Transformer-based Judge network for evaluating trading decisions.
    Outputs 3 decomposed scores (Expected Return, Risk, Regime Alignment).
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2):
        super(JudgeNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        self.transformer = TransformerEncoderWithAttention(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=0.1
        )
        
        # Evaluation head (outputs 3 quality scores: Return, Risk, Regime)
        self.eval_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 3),
            nn.Sigmoid()  # Scores between 0 and 1
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim)
        
        Returns:
            quality_score: (batch_size, 1) - average score between 0 and 1
            components: (batch_size, 3) - decomposed scores (Expected Return, Risk, Regime)
            attn_weights: List of attention maps for each layer
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        
        # Project input
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x, attn_weights = self.transformer(x)
        
        # Use last timestep
        last_step = x[:, -1, :]
        
        # Get quality score components
        components = self.eval_head(last_step) # (batch_size, 3)
        score = components.mean(dim=-1, keepdim=True) # (batch_size, 1)
        
        return score, components, attn_weights


class MetaJudgeNetwork(nn.Module):
    """
    Transformer-based Meta-judge network for adaptive evaluation criteria adjustments.
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2):
        super(MetaJudgeNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        self.transformer = TransformerEncoderWithAttention(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=0.1
        )
        
        # Meta-evaluation head (outputs adjustment factor)
        self.meta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Tanh()  # Adjustment factor between -1 and 1
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim)
        
        Returns:
            adjustment: (batch_size, 1) - adjustment factor
            attn_weights: List of attention maps for each layer
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        
        # Project input
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x, attn_weights = self.transformer(x)
        
        # Use last timestep
        last_step = x[:, -1, :]
        
        # Get adjustment factor
        adjustment = self.meta_head(last_step)
        
        return adjustment, attn_weights
