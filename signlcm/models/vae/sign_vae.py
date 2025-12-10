"""
Sign Language VAE with Q-Former Encoder and Length-Aware Decoder

Architecture Overview:
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           SignVAE with Q-Former                                  │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   INPUT: pose_7d [B, T, 350]     lengths [B]                                    │
│          (variable T per sample, padded to max_T in batch)                      │
│                 │                      │                                         │
│                 │                      │                                         │
│                 ▼                      │                                         │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │                    Q-Former Encoder                              │           │
│   │                                                                  │           │
│   │   ┌───────────────┐     ┌─────────────────────────┐             │           │
│   │   │ Input Proj    │     │  Learnable Queries      │             │           │
│   │   │ 350 → hidden  │     │  [1, K, hidden]         │             │           │
│   │   └───────┬───────┘     │  K = num_queries (8~16) │             │           │
│   │           │             └───────────┬─────────────┘             │           │
│   │           │                         │                           │           │
│   │           ▼                         ▼                           │           │
│   │   ┌─────────────────────────────────────────────────┐          │           │
│   │   │              Cross-Attention Layers              │          │           │
│   │   │                                                  │          │           │
│   │   │   queries attend to pose sequence               │          │           │
│   │   │   with masking for valid frames                 │          │           │
│   │   │                                                  │          │           │
│   │   │   × N layers                                    │          │           │
│   │   └────────────────────┬────────────────────────────┘          │           │
│   │                        │                                        │           │
│   │                        ▼                                        │           │
│   │               [B, K, hidden]                                    │           │
│   │                        │                                        │           │
│   │              ┌─────────┴─────────┐                             │           │
│   │              ▼                   ▼                              │           │
│   │        ┌──────────┐        ┌──────────┐                        │           │
│   │        │  μ Head  │        │  σ Head  │                        │           │
│   │        │[B,K,lat] │        │[B,K,lat] │                        │           │
│   │        └────┬─────┘        └────┬─────┘                        │           │
│   │             └─────────┬─────────┘                              │           │
│   │                       ▼                                         │           │
│   │              Reparameterization                                 │           │
│   │              z = μ + σ × ε                                     │           │
│   │                       │                                         │           │
│   └───────────────────────┼─────────────────────────────────────────┘           │
│                           │                                                      │
│                           ▼                                                      │
│                  z: [B, K, latent_dim]   (K tokens, NOT T frames!)              │
│                           │                                                      │
│ ══════════════════════════╪══════════════════════════════════════════════════   │
│                           │                                                      │
│   DECODER                 │           target_length (from lengths[B])           │
│                           │                      │                               │
│                           ▼                      ▼                               │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │                   Length-Aware Decoder                           │           │
│   │                                                                  │           │
│   │   ┌───────────────────────────────────────────────────────┐    │           │
│   │   │              Temporal Query Generation                 │    │           │
│   │   │                                                        │    │           │
│   │   │   learnable_queries: [1, max_len, hidden]             │    │           │
│   │   │           ↓                                            │    │           │
│   │   │   interpolate to target_length                        │    │           │
│   │   │           ↓                                            │    │           │
│   │   │   temporal_queries: [B, target_len, hidden]           │    │           │
│   │   └─────────────────────────┬─────────────────────────────┘    │           │
│   │                             │                                   │           │
│   │                             ▼                                   │           │
│   │   ┌───────────────────────────────────────────────────────┐    │           │
│   │   │           Cross-Attention to Latent Tokens             │    │           │
│   │   │                                                        │    │           │
│   │   │   Q = temporal_queries [B, T_out, hidden]             │    │           │
│   │   │   K,V = z_projected [B, K, hidden]                    │    │           │
│   │   │                                                        │    │           │
│   │   │   × N decoder layers                                  │    │           │
│   │   └─────────────────────────┬─────────────────────────────┘    │           │
│   │                             │                                   │           │
│   │                             ▼                                   │           │
│   │   ┌───────────────────────────────────────────────────────┐    │           │
│   │   │              Output Projection                         │    │           │
│   │   │              hidden → 350 (pose_dim)                  │    │           │
│   │   └─────────────────────────┬─────────────────────────────┘    │           │
│   │                             │                                   │           │
│   └─────────────────────────────┼───────────────────────────────────┘           │
│                                 │                                                │
│                                 ▼                                                │
│   OUTPUT: recon [B, target_length, 350]                                         │
│                                 │                                                │
│                                 ▼                                                │
│   ┌─────────────────────────────────────────────────────────────────┐           │
│   │                        Masked Loss                               │           │
│   │                                                                  │           │
│   │   For each sample i:                                            │           │
│   │       mask[i, :lengths[i]] = 1                                  │           │
│   │       mask[i, lengths[i]:] = 0                                  │           │
│   │                                                                  │           │
│   │   loss = MSE(recon * mask, target * mask) / mask.sum()          │           │
│   │        + KL_divergence(μ, σ)                                    │           │
│   │        + direction_loss + velocity_loss                         │           │
│   └─────────────────────────────────────────────────────────────────┘           │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

Key Features:
- Q-Former compresses variable-length sequences to fixed K tokens
- Length-aware decoder generates sequences of any target length
- Masked loss handles variable-length samples in batches
- Supports 7D Sign-IDD representation (350D) and 3D (150D)
- Optional body/hand split encoding

Training:
    target_length = max(lengths)  # Use batch max
    mask = create_length_mask(lengths, target_length)
    loss = masked_loss(recon, target, mask)

Inference:
    z = model.encode(pose)  # or from diffusion
    target_length = length_predictor(text_emb)  # or GT
    pose = model.decode(z, target_length)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import math

# Import Q-Former components
from signlcm.models.qformer import QFormerVAEEncoder, QFormer, PositionalEncoding


class LengthAwareDecoder(nn.Module):
    """
    Transformer Decoder that generates sequence of specified length.
    
    Uses cross-attention from temporal queries to latent tokens.
    
    Input: 
        z: [B, K, latent_dim] - Latent tokens from Q-Former
        target_length: int - Desired output sequence length
    Output: 
        [B, target_length, output_dim] - Generated pose sequence
    """
    
    def __init__(
        self,
        output_dim: int,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        num_latent_tokens: int = 8,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 500,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.max_seq_len = max_seq_len
        self.num_latent_tokens = num_latent_tokens
        
        # Project latent tokens to hidden dimension
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.latent_norm = nn.LayerNorm(hidden_dim)
        
        # Learnable temporal queries (will be interpolated for different lengths)
        self.temporal_queries = nn.Parameter(
            torch.randn(1, max_seq_len, hidden_dim) * 0.02
        )
        
        # Positional encoding for temporal queries
        self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)
        
        # Transformer decoder layers (cross-attention to latent tokens)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.temporal_queries, std=0.02)
    
    def _get_temporal_queries(
        self, 
        batch_size: int, 
        target_length: int, 
        device: torch.device
    ) -> torch.Tensor:
        """
        Get temporal queries for target length via interpolation.
        
        Returns: [B, target_length, hidden_dim]
        """
        if target_length == self.max_seq_len:
            queries = self.temporal_queries
        else:
            # Interpolate: [1, max_len, hidden] -> [1, target_len, hidden]
            queries = self.temporal_queries.transpose(1, 2)  # [1, hidden, max_len]
            queries = F.interpolate(
                queries, 
                size=target_length, 
                mode='linear', 
                align_corners=True
            )
            queries = queries.transpose(1, 2)  # [1, target_len, hidden]
        
        return queries.expand(batch_size, -1, -1)
    
    def forward(
        self,
        z: torch.Tensor,
        target_length: int,
        output_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent tokens to pose sequence of target length.
        
        Args:
            z: [B, K, latent_dim] - Latent tokens
            target_length: int - Desired output sequence length
            output_mask: [B, target_length] - Optional output mask
            
        Returns:
            output: [B, target_length, output_dim] - Generated pose sequence
        """
        B, K, D = z.shape
        device = z.device
        
        # Project latent tokens
        memory = self.latent_proj(z)  # [B, K, hidden]
        memory = self.latent_norm(memory)
        
        # Get temporal queries for target length
        tgt = self._get_temporal_queries(B, target_length, device)  # [B, T, hidden]
        tgt = self.pos_encoding(tgt)
        
        # Target padding mask (for variable length outputs)
        tgt_key_padding_mask = None
        if output_mask is not None:
            if output_mask.dim() == 3:
                output_mask = output_mask.squeeze(-1)
            tgt_key_padding_mask = ~output_mask.bool()
        
        # Transformer decoding with cross-attention to latent tokens
        h = self.transformer(
            tgt=tgt,
            memory=memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )  # [B, target_length, hidden]
        
        # Project to output dimension
        output = self.output_proj(h)  # [B, target_length, output_dim]
        
        return output


class SignVAE(nn.Module):
    """
    Sign Language VAE with Q-Former Encoder and Length-Aware Decoder.
    
    Key Features:
    - Q-Former compresses variable T to fixed K tokens
    - Decoder generates any target length
    - Optional SPL decoder for kinematic-aware pose generation
    - Masked loss for variable-length batches
    
    Latent: [B, K, latent_dim] where K = num_queries (fixed, e.g., 8)
    """
    
    def __init__(self, config: Dict):
        super().__init__()
        
        data_cfg = config['DATA']
        model_cfg = config['MODEL']['VAE']
        
        # Dimensions
        self.num_joints = data_cfg.get('NUM_JOINTS', 50)
        self.use_7d = data_cfg.get('USE_7D', True)
        
        if self.use_7d:
            self.input_dim = self.num_joints * 7  # 350
            self.joint_dim = 7
        else:
            self.input_dim = self.num_joints * 3  # 150
            self.joint_dim = 3
        
        self.latent_dim = model_cfg['LATENT_DIM']
        self.hidden_dim = model_cfg['HIDDEN_DIM']
        self.num_queries = model_cfg.get('NUM_QUERIES', 8)  # K tokens
        
        # Decoder type: 'default' or 'spl'
        self.decoder_type = model_cfg.get('DECODER_TYPE', 'default')
        
        # Q-Former Encoder
        self.encoder = QFormerVAEEncoder(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim,
            num_queries=self.num_queries,
            num_layers=model_cfg['NUM_LAYERS'],
            num_heads=model_cfg['NUM_HEADS'],
            dropout=model_cfg['DROPOUT'],
        )
        
        # Decoder selection
        if self.decoder_type == 'spl':
            # SPL-based decoder with kinematic tree
            from ..spl import SPLLengthAwareDecoder
            
            spl_cfg = model_cfg.get('SPL', {})
            self.decoder = SPLLengthAwareDecoder(
                output_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                latent_dim=self.latent_dim,
                num_latent_tokens=self.num_queries,
                num_layers=model_cfg['NUM_LAYERS'],
                num_heads=model_cfg['NUM_HEADS'],
                dropout=model_cfg['DROPOUT'],
                max_seq_len=500,
                joint_size=self.joint_dim,
                spl_hidden=spl_cfg.get('HIDDEN_DIM', 256),
                spl_layers=spl_cfg.get('NUM_LAYERS', 3),
                use_spatial_interaction=spl_cfg.get('SPATIAL_INTERACTION', True),
            )
            decoder_info = "SPL (kinematic tree)"
        else:
            # Default transformer decoder
            self.decoder = LengthAwareDecoder(
                output_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                latent_dim=self.latent_dim,
                num_latent_tokens=self.num_queries,
                num_layers=model_cfg['NUM_LAYERS'],
                num_heads=model_cfg['NUM_HEADS'],
                dropout=model_cfg['DROPOUT'],
            )
            decoder_info = "Default (transformer)"
        
        print(f"SignVAE (Q-Former) initialized:")
        print(f"  Input dim: {self.input_dim} ({'7D' if self.use_7d else '3D'})")
        print(f"  Latent: [B, {self.num_queries}, {self.latent_dim}] (K={self.num_queries} tokens)")
        print(f"  Hidden dim: {self.hidden_dim}")
        print(f"  Decoder: {decoder_info}")
    
    def encode(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode pose sequence to latent tokens.
        
        Args:
            x: [B, T, input_dim] - Input pose sequence
            mask: [B, T] - Valid frame mask (True = valid)
            
        Returns:
            z: [B, K, latent_dim] - Sampled latent tokens
            mu: [B, K, latent_dim] - Mean
            logvar: [B, K, latent_dim] - Log variance
        """
        return self.encoder(x, mask)
    
    def decode(
        self,
        z: torch.Tensor,
        target_length: int,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent tokens to pose sequence.
        
        Args:
            z: [B, K, latent_dim] - Latent tokens
            target_length: int - Target sequence length
            mask: [B, target_length] - Output mask
            
        Returns:
            output: [B, target_length, output_dim]
        """
        return self.decoder(z, target_length, mask)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        target_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass: encode and decode.
        
        Args:
            x: [B, T, input_dim] - Input pose sequence (padded to max T)
            mask: [B, T] - Valid frame mask
            lengths: [B] - Actual length of each sequence
            target_length: int - Target length (default: T)
            
        Returns:
            dict with 'recon', 'z', 'mu', 'logvar'
        """
        B, T, D = x.shape
        
        # Create mask from lengths if not provided
        if mask is None and lengths is not None:
            mask = self._create_mask(lengths, T, x.device)
        
        # Determine target length
        if target_length is None:
            target_length = T
        
        # Encode
        z, mu, logvar = self.encode(x, mask)  # [B, K, latent_dim]
        
        # Decode
        x_recon = self.decode(z, target_length, mask)  # [B, target_length, input_dim]
        
        return {
            'recon': x_recon,
            'z': z,
            'mu': mu,
            'logvar': logvar,
        }
    
    def _create_mask(
        self, 
        lengths: torch.Tensor, 
        max_len: int, 
        device: torch.device
    ) -> torch.Tensor:
        """Create boolean mask from lengths."""
        batch_size = lengths.shape[0]
        mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        return mask  # [B, max_len], True for valid positions
    
    def sample(
        self,
        num_samples: int,
        seq_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Sample from prior and decode.
        
        Args:
            num_samples: Number of samples
            seq_length: Target sequence length
            device: Device
            
        Returns:
            samples: [num_samples, seq_length, output_dim]
        """
        z = torch.randn(num_samples, self.num_queries, self.latent_dim, device=device)
        return self.decode(z, seq_length)
    
    def generate(
        self,
        z: torch.Tensor,
        seq_length: int,
    ) -> torch.Tensor:
        """
        Generate from latent.
        
        Args:
            z: [B, K, latent_dim] - Latent tokens
            seq_length: int - Target length
            
        Returns:
            poses: [B, seq_length, output_dim]
        """
        return self.decode(z, seq_length)


class VAELoss(nn.Module):
    """
    VAE Loss with masked computation for variable-length sequences.
    
    Loss Components:
    - Reconstruction loss (MSE, masked)
    - KL divergence
    - Position loss (xyz, for 7D)
    - Direction loss (bone direction, for 7D)
    - Velocity loss (temporal smoothness)
    """
    
    def __init__(self, config: Dict, use_7d: bool = True):
        super().__init__()
        
        loss_cfg = config['TRAINING'].get('LOSS', {})
        
        self.recon_weight = loss_cfg.get('RECON_WEIGHT', 1.0)
        self.kl_weight = loss_cfg.get('KL_WEIGHT', 1e-4)
        self.position_weight = loss_cfg.get('POSITION_WEIGHT', 1.0)
        self.direction_weight = loss_cfg.get('BONE_DIRECTION_WEIGHT', 0.5)
        self.velocity_weight = loss_cfg.get('VELOCITY_WEIGHT', 0.1)
        self.kl_anneal_steps = loss_cfg.get('KL_ANNEAL_STEPS', 10000)
        
        self.use_7d = use_7d
        self.step = 0
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute masked VAE loss.
        
        Args:
            outputs: dict with 'recon', 'mu', 'logvar'
            target: [B, T, D] - Ground truth poses
            mask: [B, T] - Valid frame mask (True = valid)
            lengths: [B] - Sequence lengths (alternative to mask)
            
        Returns:
            loss: Total loss
            loss_dict: Individual components
        """
        recon = outputs['recon']
        mu = outputs['mu']      # [B, K, latent_dim]
        logvar = outputs['logvar']  # [B, K, latent_dim]
        
        B, T, D = target.shape
        T_recon = recon.shape[1]
        
        # Handle length mismatch
        if T_recon != T:
            min_T = min(T, T_recon)
            target = target[:, :min_T, :]
            recon = recon[:, :min_T, :]
            T = min_T
        
        # Create mask from lengths if needed
        if mask is None and lengths is not None:
            mask = torch.arange(T, device=target.device)[None, :] < lengths[:, None]
        elif mask is None:
            mask = torch.ones(B, T, device=target.device, dtype=torch.bool)
        
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        
        mask_float = mask.float()
        valid_frames = mask_float.sum() + 1e-8
        
        # 1. Reconstruction loss (masked)
        recon_diff = (recon - target).pow(2)  # [B, T, D]
        recon_loss = (recon_diff * mask_float.unsqueeze(-1)).sum() / (valid_frames * D)
        
        # 2. Position and Direction loss (for 7D)
        pos_loss = torch.tensor(0.0, device=target.device)
        dir_loss = torch.tensor(0.0, device=target.device)
        
        if self.use_7d and D == 350:
            target_7d = target.view(B, T, 50, 7)
            recon_7d = recon.view(B, T, 50, 7)
            
            # Position (xyz: 0-2)
            pos_diff = (target_7d[..., :3] - recon_7d[..., :3]).pow(2)
            pos_loss = (pos_diff * mask_float.unsqueeze(-1).unsqueeze(-1)).sum()
            pos_loss = pos_loss / (valid_frames * 50 * 3)
            
            # Direction (4-6)
            target_dir = target_7d[..., 4:7]
            recon_dir = recon_7d[..., 4:7]
            cos_sim = F.cosine_similarity(recon_dir, target_dir, dim=-1)
            dir_loss = ((1 - cos_sim) * mask_float.unsqueeze(-1)).sum()
            dir_loss = dir_loss / (valid_frames * 50)
        
        # 3. KL divergence (for K tokens)
        # mu, logvar: [B, K, latent_dim]
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        kl_loss = kl_loss.mean()  # Average over batch and tokens
        
        # KL annealing
        kl_weight = min(1.0, self.step / max(1, self.kl_anneal_steps)) * self.kl_weight
        self.step += 1
        
        # 4. Velocity loss (masked)
        vel_loss = torch.tensor(0.0, device=target.device)
        if self.velocity_weight > 0 and T > 1:
            target_vel = target[:, 1:] - target[:, :-1]
            recon_vel = recon[:, 1:] - recon[:, :-1]
            vel_mask = mask_float[:, 1:] * mask_float[:, :-1]
            
            vel_diff = (target_vel - recon_vel).pow(2)
            vel_loss = (vel_diff * vel_mask.unsqueeze(-1)).sum()
            vel_loss = vel_loss / (vel_mask.sum() * D + 1e-8)
        
        # Total loss
        total_loss = (
            self.recon_weight * recon_loss +
            kl_weight * kl_loss +
            self.position_weight * pos_loss +
            self.direction_weight * dir_loss +
            self.velocity_weight * vel_loss
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'recon': recon_loss.item(),
            'kl': kl_loss.item(),
            'kl_weight': kl_weight,
            'position': pos_loss.item() if torch.is_tensor(pos_loss) else pos_loss,
            'direction': dir_loss.item() if torch.is_tensor(dir_loss) else dir_loss,
            'velocity': vel_loss.item() if torch.is_tensor(vel_loss) else vel_loss,
        }
        
        return total_loss, loss_dict


def create_length_mask(
    lengths: torch.Tensor,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Create boolean mask from sequence lengths.
    
    Args:
        lengths: [B] - Length of each sequence
        max_length: Maximum sequence length
        device: Device
        
    Returns:
        mask: [B, max_length] - True for valid positions
    """
    batch_size = lengths.shape[0]
    mask = torch.arange(max_length, device=device)[None, :] < lengths[:, None]
    return mask


if __name__ == "__main__":
    print("Testing SignVAE with Q-Former...")
    
    config = {
        'DATA': {
            'NUM_JOINTS': 50,
            'USE_7D': True,
        },
        'MODEL': {
            'VAE': {
                'LATENT_DIM': 256,
                'HIDDEN_DIM': 512,
                'NUM_QUERIES': 8,
                'NUM_LAYERS': 4,
                'NUM_HEADS': 8,
                'DROPOUT': 0.1,
            },
        },
        'TRAINING': {
            'LOSS': {},
        },
    }
    
    model = SignVAE(config)
    
    # Test with variable-length batch
    B = 4
    lengths = torch.tensor([80, 100, 60, 120])  # Different lengths
    max_T = lengths.max().item()
    
    # Padded input
    x = torch.randn(B, max_T, 350)
    mask = create_length_mask(lengths, max_T, x.device)
    
    print(f"\nInput: {x.shape}, lengths: {lengths.tolist()}")
    print(f"Mask shape: {mask.shape}")
    
    # Forward
    outputs = model(x, mask=mask, lengths=lengths)
    
    print(f"Latent z: {outputs['z'].shape}")  # [B, K, latent_dim]
    print(f"Recon: {outputs['recon'].shape}")  # [B, max_T, 350]
    
    # Test with different target length
    outputs2 = model(x, mask=mask, target_length=50)
    print(f"Recon (target=50): {outputs2['recon'].shape}")
    
    # Test loss
    loss_fn = VAELoss(config, use_7d=True)
    loss, loss_dict = loss_fn(outputs, x, mask=mask)
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Loss dict: {loss_dict}")
    
    # Test sampling
    samples = model.sample(num_samples=2, seq_length=75, device=x.device)
    print(f"\nSamples: {samples.shape}")
    
    print("\n✓ All tests passed!")
