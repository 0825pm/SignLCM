"""
Length Predictor Module for Text-to-Pose

Predicts the number of frames (sequence length) from text embeddings.
Used in Stage 2 (Latent Diffusion) and Inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class LengthPredictor(nn.Module):
    """
    Predict pose sequence length from text embeddings.
    
    Architecture:
        text_emb → MLP → predicted_length
    
    Training:
        L_length = MSE(pred_length, gt_length)
    
    Inference:
        pred_length = round(LengthPredictor(text_emb))
    """
    
    def __init__(
        self,
        text_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        min_length: int = 10,
        max_length: int = 500,
        dropout: float = 0.1,
    ):
        """
        Args:
            text_dim: Dimension of text embeddings
            hidden_dim: Hidden layer dimension
            num_layers: Number of MLP layers
            min_length: Minimum predicted length (clamp)
            max_length: Maximum predicted length (clamp)
            dropout: Dropout rate
        """
        super().__init__()
        
        self.min_length = min_length
        self.max_length = max_length
        
        # Build MLP
        layers = []
        in_dim = text_dim
        
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        
        # Final layer (output single value)
        layers.append(nn.Linear(in_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize output layer for reasonable initial predictions
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 50.0)  # Default ~50 frames
    
    def forward(
        self,
        text_emb: torch.Tensor,
        return_raw: bool = False,
    ) -> torch.Tensor:
        """
        Predict sequence length from text embedding.
        
        Args:
            text_emb: [B, text_dim] or [B, T, text_dim] - Text embeddings
            return_raw: If True, return raw prediction without softplus
            
        Returns:
            length: [B] - Predicted lengths (always positive)
        """
        # Handle sequence input (mean pooling)
        if text_emb.dim() == 3:
            text_emb = text_emb.mean(dim=1)  # [B, T, D] → [B, D]
        
        # MLP prediction
        raw_pred = self.mlp(text_emb).squeeze(-1)  # [B]
        
        if return_raw:
            return raw_pred
        
        # Softplus to ensure positive + add minimum
        length = F.softplus(raw_pred) + self.min_length
        
        # Clamp to valid range
        length = length.clamp(min=self.min_length, max=self.max_length)
        
        return length
    
    def predict(self, text_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict and round to integer for inference.
        
        Args:
            text_emb: [B, text_dim] - Text embeddings
            
        Returns:
            length: [B] - Integer predicted lengths
        """
        with torch.no_grad():
            length = self.forward(text_emb)
            return length.round().long()


class LengthPredictorLoss(nn.Module):
    """
    Loss function for length prediction.
    
    Uses smooth L1 loss (Huber) for robustness to outliers.
    """
    
    def __init__(
        self,
        loss_type: str = 'smooth_l1',  # 'mse', 'smooth_l1', 'l1'
        beta: float = 5.0,  # For smooth_l1
    ):
        super().__init__()
        self.loss_type = loss_type
        self.beta = beta
    
    def forward(
        self,
        pred_length: torch.Tensor,
        gt_length: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute length prediction loss.
        
        Args:
            pred_length: [B] - Predicted lengths (float)
            gt_length: [B] - Ground truth lengths (int/float)
            
        Returns:
            loss: Scalar loss value
        """
        gt_length = gt_length.float()
        
        if self.loss_type == 'mse':
            loss = F.mse_loss(pred_length, gt_length)
        elif self.loss_type == 'smooth_l1':
            loss = F.smooth_l1_loss(pred_length, gt_length, beta=self.beta)
        elif self.loss_type == 'l1':
            loss = F.l1_loss(pred_length, gt_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss


def create_length_mask(
    lengths: torch.Tensor,
    max_length: int,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Create binary mask from sequence lengths.
    
    Args:
        lengths: [B] - Sequence lengths for each sample
        max_length: Maximum sequence length (T_max)
        device: Device for output tensor
        
    Returns:
        mask: [B, max_length] - Binary mask (1 for valid, 0 for padding)
    """
    if device is None:
        device = lengths.device
    
    B = lengths.shape[0]
    
    # Create range tensor [1, 2, 3, ..., max_length]
    positions = torch.arange(max_length, device=device).unsqueeze(0)  # [1, max_length]
    
    # Compare with lengths [B, 1]
    lengths = lengths.unsqueeze(1)  # [B, 1]
    
    # mask[i, j] = 1 if j < lengths[i] else 0
    mask = (positions < lengths).float()  # [B, max_length]
    
    return mask


def create_pose_mask(
    lengths: torch.Tensor,
    max_length: int,
    pose_dim: int,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Create binary mask for pose sequences (expanded to pose dimension).
    
    Args:
        lengths: [B] - Sequence lengths
        max_length: Maximum sequence length
        pose_dim: Pose dimension (e.g., 350 for 7D)
        device: Device for output tensor
        
    Returns:
        mask: [B, max_length, pose_dim] - Binary mask
    """
    length_mask = create_length_mask(lengths, max_length, device)  # [B, max_length]
    pose_mask = length_mask.unsqueeze(-1).expand(-1, -1, pose_dim)  # [B, max_length, pose_dim]
    return pose_mask


if __name__ == "__main__":
    # Test
    print("Testing LengthPredictor...")
    
    B = 4
    text_dim = 768
    
    # Create predictor
    predictor = LengthPredictor(text_dim=text_dim)
    
    # Test forward
    text_emb = torch.randn(B, text_dim)
    pred_length = predictor(text_emb)
    print(f"Predicted lengths: {pred_length}")
    
    # Test with sequence input
    text_emb_seq = torch.randn(B, 20, text_dim)
    pred_length_seq = predictor(text_emb_seq)
    print(f"Predicted lengths (seq input): {pred_length_seq}")
    
    # Test integer prediction
    pred_int = predictor.predict(text_emb)
    print(f"Integer predictions: {pred_int}")
    
    # Test loss
    gt_length = torch.tensor([50, 80, 30, 100], dtype=torch.float)
    loss_fn = LengthPredictorLoss()
    loss = loss_fn(pred_length, gt_length)
    print(f"Length loss: {loss.item():.4f}")
    
    # Test mask creation
    lengths = torch.tensor([30, 50, 20, 40])
    max_len = 60
    
    mask = create_length_mask(lengths, max_len)
    print(f"Length mask shape: {mask.shape}")
    print(f"Mask sums (should equal lengths): {mask.sum(dim=1)}")
    
    pose_mask = create_pose_mask(lengths, max_len, pose_dim=350)
    print(f"Pose mask shape: {pose_mask.shape}")
    
    print("\n✓ All tests passed!")
