"""
Sign Language Latent Consistency Model (SignLCM)

Real-time sign language generation via consistency distillation.

Based on:
- MotionLCM: Real-time Controllable Motion Generation via Latent Consistency Model
- Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference

Key Features:
- Consistency distillation from pretrained SignLD teacher
- 1-4 step inference for real-time generation
- EMA model updates
- CFG distillation support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Union
import math
from copy import deepcopy
from tqdm import tqdm

from ..diffusion.sign_ld import SignDenoiser, TimeEmbedding


class ConsistencyScheduler:
    """
    Scheduler for Latent Consistency Model.
    
    Handles timestep mapping and noise scheduling for consistency training.
    """
    
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        num_inference_steps: int = 4,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = 'scaled_linear',
    ):
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps
        
        # Initialize beta schedule
        if beta_schedule == 'linear':
            betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == 'scaled_linear':
            betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        # Timestep schedule for inference
        self._init_timestep_schedule()
    
    def _init_timestep_schedule(self):
        """Initialize timestep schedule for LCM inference."""
        # Uniform spacing for LCM
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        self.timesteps = torch.arange(
            self.num_train_timesteps - 1,
            -1,
            -step_ratio
        )[:self.num_inference_steps]
    
    def get_scalings(self, timestep: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get c_skip and c_out for consistency function."""
        sigma = self._timestep_to_sigma(timestep)
        sigma_data = 0.5  # Data standard deviation estimate
        
        c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
        c_out = sigma * sigma_data / torch.sqrt(sigma ** 2 + sigma_data ** 2)
        
        return c_skip, c_out
    
    def _timestep_to_sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        """Convert timestep to noise level sigma."""
        alpha_cumprod = self.alphas_cumprod.to(timestep.device)[timestep]
        sigma = torch.sqrt((1 - alpha_cumprod) / alpha_cumprod)
        return sigma
    
    def add_noise(
        self,
        samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Add noise to samples at given timesteps."""
        alphas_cumprod = self.alphas_cumprod.to(samples.device)
        
        sqrt_alpha_prod = alphas_cumprod[timesteps].sqrt()
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]).sqrt()
        
        # Expand dimensions
        while sqrt_alpha_prod.dim() < samples.dim():
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        noisy_samples = sqrt_alpha_prod * samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples


class SignLCM(nn.Module):
    """
    Sign Language Latent Consistency Model.
    
    Enables 1-4 step inference for real-time sign language generation.
    """
    
    def __init__(
        self,
        config: Dict,
        vae: nn.Module,
        text_encoder: nn.Module,
        teacher: Optional[nn.Module] = None,
    ):
        super().__init__()
        
        self.config = config
        lcm_cfg = config['LCM']
        model_cfg = config['MODEL']
        
        # VAE (frozen)
        self.vae = vae
        for param in self.vae.parameters():
            param.requires_grad = False
        
        # Text encoder
        self.text_encoder = text_encoder
        
        # Get dimensions
        self.latent_dim = model_cfg['VAE']['LATENT_DIM']
        context_dim = text_encoder.embed_dim
        
        # Student denoiser (trainable)
        denoiser_cfg = model_cfg['DENOISER']
        self.denoiser = SignDenoiser(
            latent_dim=self.latent_dim,
            hidden_dim=denoiser_cfg['HIDDEN_DIM'],
            context_dim=context_dim,
            num_layers=denoiser_cfg['NUM_LAYERS'],
            num_heads=denoiser_cfg['NUM_HEADS'],
            dropout=denoiser_cfg['DROPOUT'],
            time_embed_dim=denoiser_cfg['TIME_EMBED_DIM'],
            use_cross_attention=denoiser_cfg['CROSS_ATTENTION']['ENABLED'],
        )
        
        # Initialize from teacher if provided
        if teacher is not None:
            self.denoiser.load_state_dict(teacher.denoiser.state_dict())
        
        # EMA model for consistency target
        self.ema_denoiser = deepcopy(self.denoiser)
        for param in self.ema_denoiser.parameters():
            param.requires_grad = False
        
        # Teacher model (frozen) for distillation
        self.teacher = teacher
        if teacher is not None:
            for param in self.teacher.parameters():
                param.requires_grad = False
        
        # LCM scheduler
        diff_cfg = model_cfg.get('DIFFUSION', {})
        self.scheduler = ConsistencyScheduler(
            num_train_timesteps=diff_cfg.get('NUM_TRAIN_TIMESTEPS', 1000),
            num_inference_steps=lcm_cfg['NUM_LCM_TIMESTEPS'],
            beta_start=diff_cfg.get('BETA_START', 0.00085),
            beta_end=diff_cfg.get('BETA_END', 0.012),
        )
        
        # LCM parameters
        self.num_ddim_steps = lcm_cfg['NUM_DDIM_TIMESTEPS']
        self.num_lcm_steps = lcm_cfg['NUM_LCM_TIMESTEPS']
        self.ema_decay = lcm_cfg['EMA_DECAY']
        
        # Guidance scale range
        self.w_min = lcm_cfg.get('W_MIN', 3.0)
        self.w_max = lcm_cfg.get('W_MAX', 15.0)
        
        self.input_mode = config['DATA'].get('INPUT_MODE', 'text')
        
        print(f"SignLCM initialized:")
        print(f"  Latent dim: {self.latent_dim}")
        print(f"  LCM steps: {self.num_lcm_steps}")
        print(f"  EMA decay: {self.ema_decay}")
    
    @torch.no_grad()
    def update_ema(self):
        """Update EMA model parameters."""
        for ema_param, param in zip(self.ema_denoiser.parameters(), self.denoiser.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)
    
    def encode_pose(self, pose: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode pose to latent using VAE."""
        with torch.no_grad():
            z, _, _ = self.vae.encode(pose, mask)
        return z
    
    def decode_pose(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode latent to pose using VAE."""
        with torch.no_grad():
            pose = self.vae.decode(z, mask)
        return pose
    
    def encode_text(
        self,
        texts: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode text to embeddings."""
        return self.text_encoder(texts=texts, token_ids=token_ids)
    
    def consistency_function(
        self,
        z: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        use_ema: bool = False,
    ) -> torch.Tensor:
        """
        Apply consistency function F(z_t, t, c) -> z_0.
        
        The consistency function should map any point on the PF ODE trajectory
        to the same starting point z_0.
        
        Args:
            z: [B, T, D] - Noisy latent
            timestep: [B] - Timestep
            context: [B, S, C] - Text conditioning
            use_ema: Use EMA model
            
        Returns:
            z_0_pred: [B, T, D] - Predicted clean latent
        """
        denoiser = self.ema_denoiser if use_ema else self.denoiser
        
        # Get scalings
        c_skip, c_out = self.scheduler.get_scalings(timestep)
        
        # Expand scalings
        c_skip = c_skip[:, None, None]
        c_out = c_out[:, None, None]
        
        # Model prediction (noise)
        model_output = denoiser(z, timestep, context)
        
        # Apply consistency parameterization
        # F(z, t) = c_skip * z + c_out * model_output
        z_0_pred = c_skip * z + c_out * model_output
        
        return z_0_pred
    
    def get_teacher_prediction(
        self,
        z: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        cfg_scale: float = 7.5,
    ) -> torch.Tensor:
        """
        Get teacher model's prediction using DDIM step.
        
        Args:
            z: Noisy latent
            timestep: Current timestep
            context: Text conditioning
            cfg_scale: Guidance scale
            
        Returns:
            z_prev: Denoised latent after one DDIM step
        """
        if self.teacher is None:
            raise ValueError("Teacher model required for distillation")
        
        # Teacher predicts noise
        noise_pred = self.teacher.denoiser(z, timestep, context)
        
        # CFG
        if cfg_scale != 1.0:
            null_context = torch.zeros_like(context)
            noise_pred_uncond = self.teacher.denoiser(z, timestep, null_context)
            noise_pred = noise_pred_uncond + cfg_scale * (noise_pred - noise_pred_uncond)
        
        # DDIM step to get z_{t-1}
        alphas_cumprod = self.scheduler.alphas_cumprod.to(z.device)
        alpha_t = alphas_cumprod[timestep][:, None, None]
        
        # Predict z_0
        z_0_pred = (z - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
        
        return z_0_pred
    
    def forward(
        self,
        pose: torch.Tensor,
        texts: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass with consistency distillation loss.
        
        Args:
            pose: [B, T, pose_dim] - Target pose sequence
            texts: List of text strings
            token_ids: Token ids for gloss mode
            mask: Valid frame mask
            
        Returns:
            Dictionary with loss and predictions
        """
        B = pose.shape[0]
        device = pose.device
        
        # Encode pose to latent
        z_0 = self.encode_pose(pose, mask)
        
        # Encode text
        context = self.encode_text(texts=texts, token_ids=token_ids)
        
        # Sample random timesteps
        # For LCM, we sample from the skipping schedule
        step_indices = torch.randint(0, self.num_ddim_steps - 1, (B,), device=device)
        
        # Map to actual timesteps
        timestep_schedule = torch.linspace(
            999, 0, self.num_ddim_steps, device=device
        ).long()
        
        t = timestep_schedule[step_indices]
        t_next = timestep_schedule[step_indices + 1]
        
        # Sample random guidance scale
        w = torch.rand(B, device=device) * (self.w_max - self.w_min) + self.w_min
        
        # Add noise at timestep t
        noise = torch.randn_like(z_0)
        z_t = self.scheduler.add_noise(z_0, noise, t)
        
        # Student prediction: F(z_t, t) -> z_0
        z_0_pred_student = self.consistency_function(z_t, t, context, use_ema=False)
        
        # Get teacher prediction at next timestep
        # First, denoise to z_{t_next} using teacher
        with torch.no_grad():
            if self.teacher is not None:
                # Use teacher's DDIM step
                z_0_pred_teacher = self.get_teacher_prediction(z_t, t, context, w.mean().item())
                
                # Add noise at t_next to get target for EMA
                z_t_next = self.scheduler.add_noise(z_0_pred_teacher, noise, t_next)
                
                # Target: F_ema(z_{t_next}, t_next) should equal F(z_t, t)
                z_0_pred_target = self.consistency_function(z_t_next, t_next, context, use_ema=True)
            else:
                # Self-distillation: use EMA as teacher
                z_0_pred_target = self.consistency_function(z_t, t, context, use_ema=True)
        
        # Consistency loss
        loss = self._compute_loss(z_0_pred_student, z_0_pred_target)
        
        return {
            'loss': loss,
            'z_0_pred': z_0_pred_student,
            'z_0': z_0,
            't': t,
        }
    
    def _compute_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        loss_type: str = 'huber',
    ) -> torch.Tensor:
        """Compute consistency loss."""
        if loss_type == 'mse':
            loss = F.mse_loss(pred, target)
        elif loss_type == 'huber':
            delta = self.config['LCM']['LOSS'].get('HUBER_DELTA', 0.1)
            loss = F.huber_loss(pred, target, delta=delta)
        elif loss_type == 'l1':
            loss = F.l1_loss(pred, target)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        return loss
    
    @torch.no_grad()
    def sample(
        self,
        texts: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
        seq_len: int = 100,
        num_inference_steps: int = 1,
        cfg_scale: float = 7.5,
        device: torch.device = None,
    ) -> torch.Tensor:
        """
        Generate pose sequences with few-step inference.
        
        Args:
            texts: List of text prompts
            token_ids: Token ids for gloss mode
            seq_len: Target sequence length
            num_inference_steps: Number of LCM steps (1-4 recommended)
            cfg_scale: Classifier-free guidance scale
            device: Target device
            
        Returns:
            poses: [B, seq_len, pose_dim] - Generated poses
        """
        if device is None:
            device = next(self.parameters()).device
        
        # Encode text
        context = self.encode_text(texts=texts, token_ids=token_ids)
        B = context.shape[0]
        
        # Null context for CFG
        null_context = torch.zeros_like(context) if cfg_scale != 1.0 else None
        
        # Start from random noise
        z = torch.randn(B, seq_len, self.latent_dim, device=device)
        
        # LCM timestep schedule
        # For LCM, we use a smaller number of steps
        timesteps = torch.linspace(
            999, 0, num_inference_steps + 1, device=device
        ).long()[:-1]
        
        # Few-step denoising
        for i, t in enumerate(tqdm(timesteps, desc="LCM Sampling")):
            t_batch = t.expand(B)
            
            # Apply consistency function
            z_0_pred = self.consistency_function(z, t_batch, context, use_ema=True)
            
            # CFG
            if cfg_scale != 1.0:
                z_0_pred_uncond = self.consistency_function(z, t_batch, null_context, use_ema=True)
                z_0_pred = z_0_pred_uncond + cfg_scale * (z_0_pred - z_0_pred_uncond)
            
            # For intermediate steps, add noise back
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                noise = torch.randn_like(z)
                z = self.scheduler.add_noise(z_0_pred, noise, t_next.expand(B))
            else:
                z = z_0_pred
        
        # Decode to pose
        poses = self.decode_pose(z)
        
        return poses
    
    @torch.no_grad()
    def benchmark_speed(
        self,
        seq_len: int = 100,
        num_runs: int = 100,
        warmup_runs: int = 10,
        device: torch.device = None,
    ) -> Dict[str, float]:
        """
        Benchmark inference speed.
        
        Returns:
            Dictionary with timing statistics
        """
        import time
        
        if device is None:
            device = next(self.parameters()).device
        
        # Dummy inputs
        dummy_text = ["A person signs hello."]
        
        # Warmup
        for _ in range(warmup_runs):
            _ = self.sample(
                texts=dummy_text,
                seq_len=seq_len,
                num_inference_steps=1,
                device=device,
            )
        
        # Synchronize CUDA
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        # Benchmark
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            
            _ = self.sample(
                texts=dummy_text,
                seq_len=seq_len,
                num_inference_steps=1,
                device=device,
            )
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms
        
        times = torch.tensor(times)
        
        return {
            'mean_ms': times.mean().item(),
            'std_ms': times.std().item(),
            'min_ms': times.min().item(),
            'max_ms': times.max().item(),
            'fps': 1000.0 / times.mean().item(),
        }


def create_sign_lcm(
    config: Dict,
    vae: nn.Module,
    text_encoder: nn.Module,
    teacher: Optional[nn.Module] = None,
) -> SignLCM:
    """Factory function to create SignLCM."""
    return SignLCM(config, vae, text_encoder, teacher)


if __name__ == "__main__":
    print("Sign LCM module loaded successfully!")
    print("Features:")
    print("  - Consistency distillation from teacher")
    print("  - 1-4 step inference")
    print("  - EMA model updates")
    print("  - CFG support")
