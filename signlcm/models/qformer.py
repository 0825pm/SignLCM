"""
Q-Former Module for SignLCM

BLIP-2 style Q-Former that compresses variable-length sequences 
into fixed number of tokens using learnable queries + cross-attention.

Architecture:
    Input: [B, T, D] (variable T)
    Queries: [1, K, D] (learnable, K is fixed e.g. 8 or 16)
    Output: [B, K, D] (fixed K tokens)

Reference:
    - BLIP-2: https://arxiv.org/abs/2301.12597
    - Perceiver: https://arxiv.org/abs/2103.03206

Pipeline Overview:
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Q-Former Encoder                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Input Sequence                    Learnable Queries                        │
│   [B, T, hidden]                    [1, K, hidden]                           │
│        │                                  │                                  │
│        ▼                                  ▼                                  │
│   ┌─────────────┐                   ┌───────────┐                           │
│   │   Input     │                   │  Expand   │                           │
│   │ Projection  │                   │  to batch │                           │
│   └──────┬──────┘                   └─────┬─────┘                           │
│          │                                │                                  │
│          │         ┌──────────────────────┘                                 │
│          │         │                                                         │
│          ▼         ▼                                                         │
│   ┌─────────────────────────────────────────────┐                           │
│   │            Cross-Attention Block             │                           │
│   │                                              │                           │
│   │   Q = queries    K,V = input_sequence       │                           │
│   │                                              │                           │
│   │   Attention(Q, K, V) with mask              │                           │
│   │        ↓                                     │                           │
│   │   Feed-Forward Network                       │                           │
│   │        ↓                                     │                           │
│   │   × N layers                                │                           │
│   └────────────────────┬────────────────────────┘                           │
│                        │                                                     │
│                        ▼                                                     │
│   Output: [B, K, hidden]  (fixed K tokens regardless of input T)            │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CrossAttentionBlock(nn.Module):
    """
    Cross-attention block: queries attend to input sequence.
    
    Q = queries [B, K, D]
    K, V = input [B, T, D]
    Output = [B, K, D]
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_self_attention: bool = True,
    ):
        super().__init__()
        
        self.use_self_attention = use_self_attention
        
        # Self-attention on queries (optional)
        if use_self_attention:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.self_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Cross-attention: queries attend to input
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
    
    def forward(
        self,
        queries: torch.Tensor,
        input_seq: torch.Tensor,
        input_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: [B, K, D] - Learnable query tokens
            input_seq: [B, T, D] - Input sequence
            input_mask: [B, T] - True for valid positions
            
        Returns:
            output: [B, K, D] - Updated query tokens
        """
        # Self-attention on queries
        if self.use_self_attention:
            q_self = self.self_attn_norm(queries)
            q_self, _ = self.self_attn(q_self, q_self, q_self)
            queries = queries + q_self
        
        # Cross-attention: queries attend to input
        q_cross = self.cross_attn_norm(queries)
        
        # Create key padding mask if provided
        key_padding_mask = None
        if input_mask is not None:
            key_padding_mask = ~input_mask.bool()  # True = masked (ignored)
        
        q_cross, _ = self.cross_attn(
            query=q_cross,
            key=input_seq,
            value=input_seq,
            key_padding_mask=key_padding_mask,
        )
        queries = queries + q_cross
        
        # Feed-forward
        q_ffn = self.ffn_norm(queries)
        queries = queries + self.ffn(q_ffn)
        
        return queries


class QFormer(nn.Module):
    """
    Q-Former: Compresses variable-length sequences to fixed tokens.
    
    BLIP-2 style architecture using learnable queries and cross-attention.
    
    Input: [B, T, input_dim] (T can vary)
    Output: [B, num_queries, output_dim] (fixed size)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 256,
        num_queries: int = 8,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 500,
        use_self_attention: bool = True,
    ):
        super().__init__()
        
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # Positional encoding for input sequence
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim) * 0.02)
        
        # Cross-attention layers
        self.layers = nn.ModuleList([
            CrossAttentionBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                use_self_attention=use_self_attention,
            )
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.query_tokens, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compress input sequence to fixed number of tokens.
        
        Args:
            x: [B, T, input_dim] - Input sequence (variable T)
            mask: [B, T] - True for valid positions
            
        Returns:
            output: [B, num_queries, output_dim] - Fixed size output
        """
        B, T, D = x.shape
        
        # Project input
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = self.pos_encoding(x)
        
        # Expand queries for batch
        queries = self.query_tokens.expand(B, -1, -1)  # [B, K, hidden]
        
        # Apply cross-attention layers
        for layer in self.layers:
            queries = layer(queries, x, mask)
        
        # Output projection
        output = self.output_norm(queries)
        output = self.output_proj(output)  # [B, K, output_dim]
        
        return output


class QFormerVAEEncoder(nn.Module):
    """
    Q-Former based VAE Encoder.
    
    Compresses variable-length pose sequence to fixed latent tokens,
    then applies VAE reparameterization.
    
    Pipeline:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                         QFormerVAEEncoder                                │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │   Input: [B, T, pose_dim]                                               │
    │              │                                                           │
    │              ▼                                                           │
    │   ┌────────────────────────┐                                            │
    │   │       Q-Former         │                                            │
    │   │  [B,T,pose] → [B,K,H]  │                                            │
    │   └───────────┬────────────┘                                            │
    │               │                                                          │
    │         ┌─────┴─────┐                                                   │
    │         ▼           ▼                                                   │
    │   ┌──────────┐ ┌──────────┐                                             │
    │   │  μ Head  │ │  σ Head  │                                             │
    │   │[B,K,lat] │ │[B,K,lat] │                                             │
    │   └────┬─────┘ └────┬─────┘                                             │
    │        └──────┬─────┘                                                   │
    │               ▼                                                          │
    │   ┌────────────────────────┐                                            │
    │   │   Reparameterization   │                                            │
    │   │   z = μ + σ × ε        │                                            │
    │   └───────────┬────────────┘                                            │
    │               │                                                          │
    │               ▼                                                          │
    │   Output: z [B, K, latent_dim]                                          │
    │           μ [B, K, latent_dim]                                          │
    │           logvar [B, K, latent_dim]                                     │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        num_queries: int = 8,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 500,
    ):
        super().__init__()
        
        self.num_queries = num_queries
        self.latent_dim = latent_dim
        
        # Q-Former backbone
        self.qformer = QFormer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,  # Keep hidden dim for μ/σ heads
            num_queries=num_queries,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        
        # VAE heads (per-token μ and σ)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode pose sequence to latent tokens.
        
        Args:
            x: [B, T, input_dim] - Input pose sequence
            mask: [B, T] - Valid frame mask
            
        Returns:
            z: [B, K, latent_dim] - Sampled latent tokens
            mu: [B, K, latent_dim] - Mean
            logvar: [B, K, latent_dim] - Log variance
        """
        # Q-Former compression
        h = self.qformer(x, mask)  # [B, K, hidden_dim]
        
        # VAE parameters
        mu = self.fc_mu(h)  # [B, K, latent_dim]
        logvar = self.fc_logvar(h)  # [B, K, latent_dim]
        
        # Reparameterization
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std  # [B, K, latent_dim]
        
        return z, mu, logvar


class LengthPredictor(nn.Module):
    """
    Predicts sequence length from text embeddings.
    
    Used in Stage 2 (Latent Diffusion) to predict target length for decoding.
    
    Pipeline:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                          LengthPredictor                                 │
    ├─────────────────────────────────────────────────────────────────────────┤
    │                                                                          │
    │   Input: text_emb [B, L, D]                                             │
    │              │                                                           │
    │              ▼                                                           │
    │   ┌────────────────────────┐                                            │
    │   │   Attention Pooling    │                                            │
    │   │   or Mean Pooling      │                                            │
    │   │   [B, L, D] → [B, D]   │                                            │
    │   └───────────┬────────────┘                                            │
    │               │                                                          │
    │               ▼                                                          │
    │   ┌────────────────────────┐                                            │
    │   │         MLP            │                                            │
    │   │   [B, D] → [B, 1]      │                                            │
    │   └───────────┬────────────┘                                            │
    │               │                                                          │
    │               ▼                                                          │
    │   Output: pred_length [B]  (positive value via softplus)                │
    │                                                                          │
    └─────────────────────────────────────────────────────────────────────────┘
    """
    
    def __init__(
        self,
        text_dim: int,
        hidden_dim: int = 256,
        min_length: int = 10,
        max_length: int = 500,
        pooling: str = 'attention',
    ):
        super().__init__()
        
        self.min_length = min_length
        self.max_length = max_length
        self.pooling = pooling
        
        # Attention pooling
        if pooling == 'attention':
            self.pool_attention = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        
        # MLP for length prediction
        self.mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
    
    def _pool(self, text_emb: torch.Tensor, text_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Pool text embeddings to single vector.
        
        Args:
            text_emb: [B, L, D]
            text_mask: [B, L] - True for valid positions
            
        Returns:
            pooled: [B, D]
        """
        if text_mask is None:
            text_mask = torch.ones(text_emb.shape[0], text_emb.shape[1], 
                                   device=text_emb.device, dtype=torch.bool)
        
        if self.pooling == 'attention':
            attn_weights = self.pool_attention(text_emb).squeeze(-1)  # [B, L]
            attn_weights = attn_weights.masked_fill(~text_mask, float('-inf'))
            attn_weights = F.softmax(attn_weights, dim=1)
            pooled = (text_emb * attn_weights.unsqueeze(-1)).sum(dim=1)
        else:
            # Mean pooling
            mask_expanded = text_mask.unsqueeze(-1).float()
            pooled = (text_emb * mask_expanded).sum(dim=1) / (mask_expanded.sum(dim=1) + 1e-8)
        
        return pooled
    
    def forward(
        self,
        text_emb: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict sequence length from text embeddings.
        
        Args:
            text_emb: [B, L, D] - Text embeddings
            text_mask: [B, L] - Valid token mask
            
        Returns:
            pred_length: [B] - Predicted lengths (continuous, clipped to range)
        """
        # Pool to single vector
        pooled = self._pool(text_emb, text_mask)  # [B, D]
        
        # Predict length
        pred = self.mlp(pooled).squeeze(-1)  # [B]
        
        # Apply softplus to ensure positive, then add minimum
        pred_length = F.softplus(pred) + self.min_length
        
        # Clip to max length
        pred_length = torch.clamp(pred_length, self.min_length, self.max_length)
        
        return pred_length
    
    def compute_loss(
        self,
        pred_length: torch.Tensor,
        gt_length: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute length prediction loss.
        
        Args:
            pred_length: [B] - Predicted lengths
            gt_length: [B] - Ground truth lengths
            
        Returns:
            loss: Scalar loss value
        """
        # L1 loss (more robust to outliers than MSE)
        loss = F.l1_loss(pred_length, gt_length.float())
        return loss


if __name__ == "__main__":
    print("Testing Q-Former components...")
    
    # Test Q-Former
    B, T, D = 4, 100, 350
    qformer = QFormer(
        input_dim=D,
        hidden_dim=512,
        output_dim=256,
        num_queries=8,
        num_layers=4,
    )
    
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 80:] = False  # Variable length
    
    out = qformer(x, mask)
    print(f"Q-Former: {x.shape} → {out.shape}")  # [4, 100, 350] → [4, 8, 256]
    
    # Test Q-Former VAE Encoder
    encoder = QFormerVAEEncoder(
        input_dim=D,
        hidden_dim=512,
        latent_dim=256,
        num_queries=8,
    )
    
    z, mu, logvar = encoder(x, mask)
    print(f"Encoder: z={z.shape}, mu={mu.shape}")  # [4, 8, 256]
    
    # Test Length Predictor
    predictor = LengthPredictor(text_dim=768, hidden_dim=256)
    text_emb = torch.randn(B, 20, 768)
    pred_len = predictor(text_emb)
    print(f"Length Predictor: {text_emb.shape} → pred_length={pred_len.shape}")
    print(f"  Predicted lengths: {pred_len.tolist()}")
    
    print("\n✓ All tests passed!")
