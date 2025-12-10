"""
Sign Language Latent Diffusion Model (SignLD) with Q-Former Latent

Architecture Overview:
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     Stage 2: Latent Diffusion Training                           │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   INPUTS:                                                                        │
│   - text: List[str]                                                             │
│   - pose_7d: [B, T, 350]                                                        │
│   - lengths: [B]                                                                │
│                                                                                  │
│   ┌─────────────────────────────────────────────────────────────────────────┐   │
│   │                         Text Encoder (mBERT)                             │   │
│   │                                                                          │   │
│   │   text ───► Tokenize ───► BERT ───► text_emb [B, L, 768]                │   │
│   └──────────────────────────────┬──────────────────────────────────────────┘   │
│                                  │                                               │
│                    ┌─────────────┴─────────────┐                                │
│                    │                           │                                │
│                    ▼                           ▼                                │
│   ┌────────────────────────────┐  ┌────────────────────────────┐               │
│   │     Length Predictor       │  │        VAE Encoder         │               │
│   │                            │  │        (frozen)            │               │
│   │   text_emb ───► MLP        │  │                            │               │
│   │              ↓             │  │   pose ───► Q-Former       │               │
│   │   pred_length [B]          │  │              ↓             │               │
│   └─────────────┬──────────────┘  │   z_gt [B, K, latent_dim]  │               │
│                 │                  └─────────────┬──────────────┘               │
│                 │                                │                              │
│                 │                                ▼                              │
│                 │        ┌───────────────────────────────────────┐             │
│                 │        │         Forward Diffusion              │             │
│                 │        │                                        │             │
│                 │        │   t ~ Uniform(0, T)                   │             │
│                 │        │   ε ~ N(0, I)                         │             │
│                 │        │   z_t = √ᾱ_t × z_gt + √(1-ᾱ_t) × ε   │             │
│                 │        │                                        │             │
│                 │        │   z_noisy: [B, K, latent_dim]         │             │
│                 │        └──────────────────┬────────────────────┘             │
│                 │                           │                                   │
│                 │                           ▼                                   │
│                 │        ┌───────────────────────────────────────┐             │
│                 │        │            Denoiser                    │             │
│                 │        │                                        │             │
│                 │        │   Inputs:                              │             │
│                 │        │   - z_noisy [B, K, latent_dim]        │             │
│                 │        │   - timestep t                         │             │
│                 │        │   - text_emb [B, L, 768]              │             │
│                 │        │                                        │             │
│                 │        │   Transformer with:                   │             │
│                 │        │   - Self-attention on K tokens        │             │
│                 │        │   - Cross-attention to text           │             │
│                 │        │   - Time embedding modulation         │             │
│                 │        │                                        │             │
│                 │        │   Output: ε_pred [B, K, latent_dim]   │             │
│                 │        └──────────────────┬────────────────────┘             │
│                 │                           │                                   │
│                 │                           ▼                                   │
│                 │        ┌───────────────────────────────────────┐             │
│                 │        │         Diffusion Loss                 │             │
│                 │        │                                        │             │
│                 │        │   L_diff = MSE(ε_pred, ε)             │             │
│                 │        └──────────────────┬────────────────────┘             │
│                 │                           │                                   │
│                 ▼                           │                                   │
│   ┌────────────────────────────┐           │                                   │
│   │       Length Loss          │           │                                   │
│   │                            │           │                                   │
│   │   L_len = SmoothL1(        │           │                                   │
│   │     pred_length, lengths)  │           │                                   │
│   └─────────────┬──────────────┘           │                                   │
│                 │                           │                                   │
│                 └───────────┬───────────────┘                                   │
│                             │                                                    │
│                             ▼                                                    │
│                  Total Loss = L_diff + λ × L_len                                │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘

Inference Pipeline:
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           Inference                                              │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   text ───► Text Encoder ───► text_emb [B, L, 768]                              │
│                                    │                                             │
│                    ┌───────────────┴───────────────┐                            │
│                    │                               │                            │
│                    ▼                               ▼                            │
│   ┌─────────────────────────┐    ┌─────────────────────────────┐               │
│   │   Length Predictor      │    │     DDIM Sampling            │               │
│   │                         │    │                              │               │
│   │   pred_length [B]       │    │   z_T ~ N(0, I)              │               │
│   └────────────┬────────────┘    │   for t in [T, T-1, ..., 0]: │               │
│                │                  │     ε_pred = Denoiser(z_t)   │               │
│                │                  │     z_{t-1} = DDIM_step()    │               │
│                │                  │                              │               │
│                │                  │   z_0: [B, K, latent_dim]    │               │
│                │                  └─────────────┬───────────────┘               │
│                │                                │                                │
│                └────────────────┬───────────────┘                                │
│                                 │                                                │
│                                 ▼                                                │
│                  ┌─────────────────────────────────┐                            │
│                  │       VAE Decoder (frozen)       │                            │
│                  │                                  │                            │
│                  │   z_0 + pred_length              │                            │
│                  │        ↓                         │                            │
│                  │   pose_7d [B, pred_length, 350]  │                            │
│                  └─────────────────────────────────┘                            │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Union
import math
from tqdm import tqdm

from ..length_predictor import LengthPredictor


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""
    
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )
    
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half_dim, device=timesteps.device) / half_dim
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        if self.dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        
        return self.mlp(embedding)


class DenoiserBlock(nn.Module):
    """Single denoiser block with self-attention, cross-attention, and FFN."""
    
    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Cross-attention (for text conditioning)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        self.context_proj = nn.Linear(context_dim, hidden_dim) if context_dim != hidden_dim else nn.Identity()
        
        # Feed-forward
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        
        # Time embedding modulation
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, K, hidden_dim] - Latent tokens
            time_emb: [B, hidden_dim] - Time embedding
            context: [B, L, context_dim] - Text embeddings
            context_mask: [B, L] - Text mask
        """
        # Time modulation
        time_params = self.time_proj(time_emb)
        scale, shift = time_params.chunk(2, dim=-1)
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
        
        # Self-attention with modulation
        x_norm = self.self_attn_norm(x)
        x_norm = x_norm * (1 + scale) + shift
        
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # Cross-attention to text
        if context is not None:
            x_norm = self.cross_attn_norm(x)
            context_proj = self.context_proj(context)
            
            key_padding_mask = None
            if context_mask is not None:
                key_padding_mask = ~context_mask.bool()
            
            cross_out, _ = self.cross_attn(
                x_norm, context_proj, context_proj,
                key_padding_mask=key_padding_mask,
            )
            x = x + cross_out
        
        # Feed-forward
        x = x + self.ffn(x)
        
        return x


class SignDenoiser(nn.Module):
    """
    Transformer-based Denoiser for Q-Former latent tokens.
    
    Input: z_noisy [B, K, latent_dim], timestep, text_emb
    Output: noise_pred [B, K, latent_dim]
    """
    
    def __init__(
        self,
        latent_dim: int = 256,
        num_latent_tokens: int = 8,
        hidden_dim: int = 512,
        context_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_latent_tokens = num_latent_tokens
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        
        # Time embedding
        self.time_embed = TimeEmbedding(hidden_dim)
        
        # Learnable position embedding for K tokens
        self.pos_embed = nn.Parameter(torch.randn(1, num_latent_tokens, hidden_dim) * 0.02)
        
        # Denoiser blocks
        self.blocks = nn.ModuleList([
            DenoiserBlock(
                hidden_dim=hidden_dim,
                context_dim=context_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, latent_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
    
    def forward(
        self,
        z_noisy: torch.Tensor,
        timesteps: torch.Tensor,
        text_emb: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict noise from noisy latent.
        
        Args:
            z_noisy: [B, K, latent_dim] - Noisy latent tokens
            timesteps: [B] - Diffusion timesteps
            text_emb: [B, L, context_dim] - Text embeddings
            text_mask: [B, L] - Text attention mask
            
        Returns:
            noise_pred: [B, K, latent_dim] - Predicted noise
        """
        B, K, D = z_noisy.shape
        
        # Project input
        h = self.input_proj(z_noisy)  # [B, K, hidden]
        h = h + self.pos_embed[:, :K, :]
        
        # Time embedding
        time_emb = self.time_embed(timesteps)  # [B, hidden]
        
        # Apply denoiser blocks
        for block in self.blocks:
            h = block(h, time_emb, text_emb, text_mask)
        
        # Output projection
        h = self.output_norm(h)
        noise_pred = self.output_proj(h)  # [B, K, latent_dim]
        
        return noise_pred


class SignLatentDiffusion(nn.Module):
    """
    Sign Language Latent Diffusion with Q-Former VAE.
    
    Components:
    - VAE (frozen): Encode poses to K latent tokens
    - Text Encoder: Encode text to embeddings
    - Denoiser: Predict noise for diffusion
    - Length Predictor: Predict sequence length from text
    """
    
    def __init__(
        self,
        config: Dict,
        vae: nn.Module,
        text_encoder: nn.Module,
    ):
        super().__init__()
        
        model_cfg = config['MODEL']
        diff_cfg = model_cfg['DIFFUSION']
        
        # VAE (frozen)
        self.vae = vae
        for param in self.vae.parameters():
            param.requires_grad = False
        
        # Text encoder
        self.text_encoder = text_encoder
        
        # Get dimensions
        self.latent_dim = model_cfg['VAE']['LATENT_DIM']
        self.num_latent_tokens = model_cfg['VAE'].get('NUM_QUERIES', 8)
        context_dim = text_encoder.embed_dim
        
        # Denoiser
        denoiser_cfg = model_cfg['DENOISER']
        self.denoiser = SignDenoiser(
            latent_dim=self.latent_dim,
            num_latent_tokens=self.num_latent_tokens,
            hidden_dim=denoiser_cfg['HIDDEN_DIM'],
            context_dim=context_dim,
            num_layers=denoiser_cfg['NUM_LAYERS'],
            num_heads=denoiser_cfg['NUM_HEADS'],
            dropout=denoiser_cfg['DROPOUT'],
        )
        
        # Length Predictor
        length_cfg = model_cfg.get('LENGTH_PREDICTOR', {})
        self.length_predictor = LengthPredictor(
            text_dim=context_dim,
            hidden_dim=length_cfg.get('HIDDEN_DIM', 256),
            min_length=length_cfg.get('MIN_LENGTH', 10),
            max_length=length_cfg.get('MAX_LENGTH', 500),
        )
        self.length_loss_weight = length_cfg.get('LOSS_WEIGHT', 1.0)
        
        # Diffusion parameters
        self.num_timesteps = diff_cfg['NUM_TRAIN_TIMESTEPS']
        self.prediction_type = diff_cfg.get('PREDICTION_TYPE', 'epsilon')
        
        self._init_beta_schedule(diff_cfg)
        
        # CFG
        cfg_config = config['TRAINING'].get('CFG', {})
        self.cfg_enabled = cfg_config.get('ENABLED', True)
        self.uncond_prob = cfg_config.get('UNCOND_PROB', 0.1)
        
        print(f"SignLatentDiffusion initialized:")
        print(f"  Latent: [B, {self.num_latent_tokens}, {self.latent_dim}]")
        print(f"  Timesteps: {self.num_timesteps}")
        print(f"  CFG enabled: {self.cfg_enabled}")
    
    def _init_beta_schedule(self, config: Dict):
        """Initialize diffusion noise schedule."""
        schedule_type = config.get('BETA_SCHEDULE', 'scaled_linear')
        beta_start = config.get('BETA_START', 0.00085)
        beta_end = config.get('BETA_END', 0.012)
        
        if schedule_type == 'linear':
            betas = torch.linspace(beta_start, beta_end, self.num_timesteps)
        elif schedule_type == 'scaled_linear':
            betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, self.num_timesteps) ** 2
        elif schedule_type == 'cosine':
            s = 0.008
            steps = torch.arange(self.num_timesteps + 1, dtype=torch.float64)
            alphas_cumprod = torch.cos((steps / self.num_timesteps + s) / (1 + s) * math.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0, 0.999)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule_type}")
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer('betas', betas.float())
        self.register_buffer('alphas', alphas.float())
        self.register_buffer('alphas_cumprod', alphas_cumprod.float())
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev.float())
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod).float())
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod).float())
    
    def encode_pose(
        self, 
        pose: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode pose to latent tokens using frozen VAE."""
        with torch.no_grad():
            z, _, _ = self.vae.encode(pose, mask)
        return z  # [B, K, latent_dim]
    
    def decode_pose(
        self, 
        z: torch.Tensor, 
        target_length: int,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Decode latent tokens to pose using frozen VAE."""
        with torch.no_grad():
            pose = self.vae.decode(z, target_length, mask)
        return pose  # [B, target_length, pose_dim]
    
    def encode_text(
        self,
        text: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode text to embeddings."""
        with torch.no_grad():
            text_emb, text_mask = self.text_encoder(text)
        return text_emb, text_mask
    
    def add_noise(
        self,
        z_clean: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to clean latent."""
        if noise is None:
            noise = torch.randn_like(z_clean)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting: [B] -> [B, 1, 1]
        while sqrt_alpha.dim() < z_clean.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        z_noisy = sqrt_alpha * z_clean + sqrt_one_minus_alpha * noise
        return z_noisy, noise
    
    def forward(
        self,
        pose: torch.Tensor,
        text: List[str],
        lengths: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            pose: [B, T, pose_dim] - Input poses (7D format)
            text: List[str] - Text inputs
            lengths: [B] - Sequence lengths
            mask: [B, T] - Valid frame mask
            
        Returns:
            Dict with losses
        """
        B = pose.shape[0]
        device = pose.device
        
        # Encode pose to latent
        z_clean = self.encode_pose(pose, mask)  # [B, K, latent_dim]
        
        # Encode text
        text_emb, text_mask = self.encode_text(text)  # [B, L, context_dim]
        
        # Sample random timesteps
        timesteps = torch.randint(0, self.num_timesteps, (B,), device=device)
        
        # Add noise
        z_noisy, noise = self.add_noise(z_clean, timesteps)
        
        # CFG: randomly drop text conditioning
        if self.cfg_enabled and self.training:
            drop_mask = torch.rand(B, device=device) < self.uncond_prob
            if drop_mask.any():
                # Zero out text embeddings for dropped samples
                text_emb = text_emb.clone()
                text_emb[drop_mask] = 0
        
        # Predict noise
        noise_pred = self.denoiser(z_noisy, timesteps, text_emb, text_mask)
        
        # Diffusion loss
        diff_loss = F.mse_loss(noise_pred, noise)
        
        # Length prediction loss
        pred_length = self.length_predictor(text_emb, text_mask)
        length_loss = self.length_predictor.compute_loss(pred_length, lengths)
        
        # Total loss
        total_loss = diff_loss + self.length_loss_weight * length_loss
        
        return {
            'loss': total_loss,
            'diff_loss': diff_loss,
            'length_loss': length_loss,
            'pred_length': pred_length,
        }
    
    @torch.no_grad()
    def sample(
        self,
        text: List[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        target_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate poses from text using DDIM sampling.
        
        Args:
            text: List[str] - Text inputs
            num_inference_steps: Number of DDIM steps
            guidance_scale: CFG scale
            target_length: Override predicted length
            
        Returns:
            poses: [B, T, pose_dim] - Generated poses
            pred_lengths: [B] - Predicted/used lengths
        """
        B = len(text)
        device = next(self.parameters()).device
        
        # Encode text
        text_emb, text_mask = self.encode_text(text)
        
        # Predict length
        pred_lengths = self.length_predictor(text_emb, text_mask)
        if target_length is not None:
            pred_lengths = torch.full((B,), target_length, device=device)
        
        # Initialize noise
        z = torch.randn(B, self.num_latent_tokens, self.latent_dim, device=device)
        
        # DDIM sampling
        step_ratio = self.num_timesteps // num_inference_steps
        timesteps = torch.arange(0, self.num_timesteps, step_ratio, device=device).flip(0)
        
        for i, t in enumerate(tqdm(timesteps, desc="DDIM Sampling")):
            t_batch = t.expand(B)
            
            # CFG: conditional and unconditional predictions
            if guidance_scale > 1.0:
                # Unconditional prediction
                noise_uncond = self.denoiser(z, t_batch, torch.zeros_like(text_emb), text_mask)
                # Conditional prediction
                noise_cond = self.denoiser(z, t_batch, text_emb, text_mask)
                # CFG combination
                noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            else:
                noise_pred = self.denoiser(z, t_batch, text_emb, text_mask)
            
            # DDIM step
            alpha_t = self.alphas_cumprod[t]
            if i + 1 < len(timesteps):
                alpha_t_prev = self.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_t_prev = torch.tensor(1.0, device=device)
            
            # Predict x0
            pred_x0 = (z - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            
            # DDIM update
            z = torch.sqrt(alpha_t_prev) * pred_x0 + torch.sqrt(1 - alpha_t_prev) * noise_pred
        
        # Decode to poses
        max_length = int(pred_lengths.max().item())
        poses = self.decode_pose(z, max_length)
        
        return poses, pred_lengths


def create_sign_ld(config: Dict, vae: nn.Module, text_encoder: nn.Module) -> SignLatentDiffusion:
    """Factory function to create SignLatentDiffusion."""
    return SignLatentDiffusion(config, vae, text_encoder)


if __name__ == "__main__":
    print("Testing SignLatentDiffusion...")
    
    # Mock VAE
    class MockVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.latent_dim = 256
            self.num_queries = 8
        
        def encode(self, x, mask=None):
            B = x.shape[0]
            z = torch.randn(B, self.num_queries, self.latent_dim)
            return z, z, torch.zeros_like(z)
        
        def decode(self, z, target_length, mask=None):
            B = z.shape[0]
            return torch.randn(B, target_length, 350)
    
    # Mock Text Encoder
    class MockTextEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 768
        
        def forward(self, text):
            B = len(text)
            emb = torch.randn(B, 20, self.embed_dim)
            mask = torch.ones(B, 20, dtype=torch.bool)
            return emb, mask
    
    config = {
        'MODEL': {
            'VAE': {'LATENT_DIM': 256, 'NUM_QUERIES': 8},
            'DIFFUSION': {
                'NUM_TRAIN_TIMESTEPS': 1000,
                'BETA_SCHEDULE': 'scaled_linear',
                'BETA_START': 0.00085,
                'BETA_END': 0.012,
            },
            'DENOISER': {
                'HIDDEN_DIM': 512,
                'NUM_LAYERS': 6,
                'NUM_HEADS': 8,
                'DROPOUT': 0.1,
            },
            'LENGTH_PREDICTOR': {},
        },
        'TRAINING': {'CFG': {'ENABLED': True, 'UNCOND_PROB': 0.1}},
    }
    
    vae = MockVAE()
    text_encoder = MockTextEncoder()
    
    model = SignLatentDiffusion(config, vae, text_encoder)
    
    # Test forward
    B = 4
    pose = torch.randn(B, 100, 350)
    text = ["hello world"] * B
    lengths = torch.tensor([80, 100, 60, 90])
    
    outputs = model(pose, text, lengths)
    print(f"Diff loss: {outputs['diff_loss'].item():.4f}")
    print(f"Length loss: {outputs['length_loss'].item():.4f}")
    print(f"Pred lengths: {outputs['pred_length'].tolist()}")
    
    print("\n✓ SignLatentDiffusion test passed!")
