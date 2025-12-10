"""
SignLCM Utility Functions

Includes:
- Configuration loading
- Metrics (MPJPE, DTW, FID)
- Visualization
- Checkpointing
"""

import os
import yaml
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

def load_config(config_path: str) -> Dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict, save_path: str):
    """Save configuration to YAML file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """Recursively merge override config into base config."""
    merged = base_config.copy()
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


# ============================================================
# 7D <-> 3D Conversion Utilities
# ============================================================

def convert_7d_to_3d(poses_7d: torch.Tensor, num_joints: int = 50) -> torch.Tensor:
    """
    Convert 7D pose representation to 3D xyz coordinates.
    
    Extracts the xyz component from Sign-IDD style 7D representation.
    7D per joint = [x, y, z, bone_length, dir_x, dir_y, dir_z]
    
    Args:
        poses_7d: [B, T, 350] or [T, 350] - 7D pose representation
        num_joints: Number of joints (default: 50)
        
    Returns:
        poses_3d: [B, T, 150] or [T, 150] - 3D xyz coordinates
    """
    squeeze_batch = False
    if poses_7d.dim() == 2:
        poses_7d = poses_7d.unsqueeze(0)
        squeeze_batch = True
    
    B, T, D = poses_7d.shape
    assert D == num_joints * 7, f"Expected {num_joints * 7}D input, got {D}D"
    
    # Reshape to [B, T, J, 7]
    poses_7d_reshaped = poses_7d.view(B, T, num_joints, 7)
    
    # Extract xyz (first 3 dims)
    poses_3d = poses_7d_reshaped[..., :3].reshape(B, T, num_joints * 3)
    
    if squeeze_batch:
        poses_3d = poses_3d.squeeze(0)
    
    return poses_3d


def convert_3d_to_7d(poses_3d: torch.Tensor, num_joints: int = 50) -> torch.Tensor:
    """
    Convert 3D xyz coordinates to 7D pose representation (Sign-IDD style).
    
    Uses the ID transform from bone_transform module.
    
    Args:
        poses_3d: [B, T, 150] or [T, 150] - 3D xyz coordinates
        num_joints: Number of joints (default: 50)
        
    Returns:
        poses_7d: [B, T, 350] or [T, 350] - 7D pose representation
    """
    from ..data.bone_transform import ID
    
    squeeze_batch = False
    if poses_3d.dim() == 2:
        poses_3d = poses_3d.unsqueeze(0)
        squeeze_batch = True
    
    poses_7d = ID(poses_3d)
    
    if squeeze_batch:
        poses_7d = poses_7d.squeeze(0)
    
    return poses_7d


# ============================================================
# Metrics
# ============================================================

def compute_mpjpe(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, num_joints: int = 50) -> torch.Tensor:
    """
    Compute Mean Per Joint Position Error.
    
    Supports both 3D format [B, T, 150] and 7D format [B, T, 350].
    For 7D format, extracts xyz from each joint's 7D representation.
    
    Args:
        pred: [B, T, J*3], [B, T, J*7], or [B, T, J, 3] - Predicted poses
        target: [B, T, J*3], [B, T, J*7], or [B, T, J, 3] - Target poses
        mask: [B, T] - Valid frame mask
        num_joints: Number of joints (default: 50)
        
    Returns:
        mpjpe: Scalar tensor (in same unit as input coordinates)
    """
    # Handle 7D format (Sign-IDD style): [B, T, 350] -> extract xyz
    if pred.dim() == 3 and pred.shape[-1] == num_joints * 7:
        # 7D format: each joint is [x, y, z, length, dir_x, dir_y, dir_z]
        B, T, D = pred.shape
        pred_7d = pred.view(B, T, num_joints, 7)
        target_7d = target.view(B, T, num_joints, 7)
        
        # Extract xyz (first 3 dimensions)
        pred = pred_7d[..., :3]      # [B, T, J, 3]
        target = target_7d[..., :3]  # [B, T, J, 3]
    
    # Handle 3D flat format: [B, T, 150] -> [B, T, J, 3]
    elif pred.dim() == 3 and pred.shape[-1] != 3:
        inferred_joints = pred.shape[-1] // 3
        pred = pred.view(*pred.shape[:-1], inferred_joints, 3)
        target = target.view(*target.shape[:-1], inferred_joints, 3)
    
    # Compute per-joint error
    error = torch.norm(pred - target, dim=-1)  # [B, T, J]
    
    # Mean over joints
    error = error.mean(dim=-1)  # [B, T]
    
    # Apply mask
    if mask is not None:
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        error = (error * mask.float()).sum() / (mask.float().sum() + 1e-8)
    else:
        error = error.mean()
    
    return error


def compute_pampjpe(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, num_joints: int = 50) -> torch.Tensor:
    """
    Compute Procrustes-Aligned MPJPE.
    
    Supports both 3D format [B, T, 150] and 7D format [B, T, 350].
    
    Args:
        pred: [B, T, J*3], [B, T, J*7], or [B, T, J, 3] - Predicted poses
        target: [B, T, J*3], [B, T, J*7], or [B, T, J, 3] - Target poses
        mask: [B, T] - Valid frame mask
        num_joints: Number of joints (default: 50)
        
    Returns:
        pampjpe: Scalar tensor
    """
    # Handle 7D format (Sign-IDD style): extract xyz
    if pred.dim() == 3 and pred.shape[-1] == num_joints * 7:
        B, T, D = pred.shape
        pred_7d = pred.view(B, T, num_joints, 7)
        target_7d = target.view(B, T, num_joints, 7)
        pred = pred_7d[..., :3]
        target = target_7d[..., :3]
    elif pred.dim() == 3 and pred.shape[-1] != 3:
        inferred_joints = pred.shape[-1] // 3
        pred = pred.view(*pred.shape[:-1], inferred_joints, 3)
        target = target.view(*target.shape[:-1], inferred_joints, 3)
    
    B, T, J, _ = pred.shape
    
    # Procrustes alignment per frame
    aligned_pred = torch.zeros_like(pred)
    for b in range(B):
        for t in range(T):
            aligned_pred[b, t] = procrustes_align(pred[b, t], target[b, t])
    
    # Compute MPJPE on aligned poses
    error = torch.norm(aligned_pred - target, dim=-1).mean(dim=-1)
    
    if mask is not None:
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        error = (error * mask.float()).sum() / (mask.float().sum() + 1e-8)
    else:
        error = error.mean()
    
    return error


def procrustes_align(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Align pred to target using Procrustes analysis.
    
    Args:
        pred: [J, 3] - Predicted pose
        target: [J, 3] - Target pose
        
    Returns:
        aligned: [J, 3] - Aligned predicted pose
    """
    # Center
    pred_mean = pred.mean(dim=0, keepdim=True)
    target_mean = target.mean(dim=0, keepdim=True)
    
    pred_centered = pred - pred_mean
    target_centered = target - target_mean
    
    # Scale
    pred_norm = torch.norm(pred_centered)
    target_norm = torch.norm(target_centered)
    
    pred_scaled = pred_centered / (pred_norm + 1e-8)
    target_scaled = target_centered / (target_norm + 1e-8)
    
    # Rotation (SVD)
    H = pred_scaled.T @ target_scaled
    U, S, Vt = torch.linalg.svd(H)
    R = Vt.T @ U.T
    
    # Handle reflection
    if torch.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Apply transformation
    aligned = (pred_scaled @ R) * target_norm + target_mean
    
    return aligned


def compute_dtw(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Dynamic Time Warping distance.
    
    Args:
        pred: [T1, D] - Predicted sequence
        target: [T2, D] - Target sequence
        
    Returns:
        dtw_distance: float
    """
    try:
        from scipy.spatial.distance import cdist
        from scipy.spatial.distance import euclidean
    except ImportError:
        raise ImportError("scipy required for DTW computation")
    
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    T1, T2 = len(pred_np), len(target_np)
    
    # Compute pairwise distances
    D = cdist(pred_np, target_np, metric='euclidean')
    
    # DTW matrix
    dtw_matrix = np.full((T1 + 1, T2 + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    for i in range(1, T1 + 1):
        for j in range(1, T2 + 1):
            cost = D[i - 1, j - 1]
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],      # insertion
                dtw_matrix[i, j - 1],      # deletion
                dtw_matrix[i - 1, j - 1]   # match
            )
    
    return dtw_matrix[T1, T2]


class MetricTracker:
    """Track and compute metrics during training/evaluation."""
    
    def __init__(self, metrics: List[str] = None):
        self.metrics = metrics or ['mpjpe', 'pampjpe', 'dtw']
        self.reset()
    
    def reset(self):
        """Reset all tracked values."""
        self.values = {m: [] for m in self.metrics}
        self.counts = {m: 0 for m in self.metrics}
    
    def update(self, metric_name: str, value: float, count: int = 1):
        """Update metric with new value."""
        if metric_name in self.values:
            self.values[metric_name].append(value * count)
            self.counts[metric_name] += count
    
    def compute(self) -> Dict[str, float]:
        """Compute average metrics."""
        results = {}
        for m in self.metrics:
            if self.counts[m] > 0:
                results[m] = sum(self.values[m]) / self.counts[m]
            else:
                results[m] = 0.0
        return results


# ============================================================
# Checkpointing
# ============================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    loss: float,
    save_path: str,
    config: Optional[Dict] = None,
    **kwargs
):
    """Save training checkpoint."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Make config pickle-safe by converting to basic types
    safe_config = None
    if config is not None:
        try:
            import copy
            import yaml
            # Deep copy and convert to yaml string, then back to dict
            # This removes any non-serializable objects
            safe_config = yaml.safe_load(yaml.dump(config, default_flow_style=False))
        except Exception:
            # If yaml conversion fails, try to extract only basic types
            safe_config = _make_pickle_safe(config)
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'loss': loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': safe_config,
    }
    
    # Filter kwargs to remove non-picklable objects
    for key, value in kwargs.items():
        if _is_picklable(value):
            checkpoint[key] = value
    
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved: {save_path}")


def _is_picklable(obj) -> bool:
    """Check if an object can be pickled."""
    import pickle
    try:
        pickle.dumps(obj)
        return True
    except (TypeError, pickle.PicklingError):
        return False


def _make_pickle_safe(obj, max_depth: int = 10) -> Any:
    """Recursively convert object to pickle-safe version."""
    if max_depth <= 0:
        return None
    
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    elif isinstance(obj, (list, tuple)):
        return type(obj)(_make_pickle_safe(item, max_depth - 1) for item in obj)
    elif isinstance(obj, dict):
        return {
            k: _make_pickle_safe(v, max_depth - 1)
            for k, v in obj.items()
            if isinstance(k, (str, int, float, bool))
        }
    elif hasattr(obj, '__dict__'):
        # Try to convert object to dict
        try:
            return _make_pickle_safe(vars(obj), max_depth - 1)
        except Exception:
            return str(obj)
    else:
        # Try to convert to string
        try:
            return str(obj)
        except Exception:
            return None


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = None,
) -> Dict:
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}, Step: {checkpoint.get('step', 'N/A')}")
    
    return checkpoint


# ============================================================
# Visualization
# ============================================================

def visualize_skeleton(
    pose: np.ndarray,
    skeleton_config: Dict = None,
    ax=None,
    color: str = 'blue',
    title: str = None,
):
    """
    Visualize a single skeleton pose.
    
    Args:
        pose: [J, 3] - Joint positions
        skeleton_config: Skeleton definition with parent indices
        ax: Matplotlib 3D axis
        color: Line color
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        raise ImportError("matplotlib required for visualization")
    
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
    
    # Default skeleton (simplified)
    if skeleton_config is None:
        from ..data.bone_transform import PHOENIX_SKELETON
        skeleton_config = PHOENIX_SKELETON
    
    # Plot joints
    ax.scatter(pose[:, 0], pose[:, 1], pose[:, 2], c=color, s=20)
    
    # Plot bones
    parent_indices = skeleton_config.get('parent_indices', {})
    for child, parent in parent_indices.items():
        if child < len(pose) and parent < len(pose):
            ax.plot(
                [pose[parent, 0], pose[child, 0]],
                [pose[parent, 1], pose[child, 1]],
                [pose[parent, 2], pose[child, 2]],
                c=color, linewidth=1
            )
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    if title:
        ax.set_title(title)
    
    return ax


def create_pose_animation(
    poses: np.ndarray,
    output_path: str,
    fps: int = 25,
    skeleton_config: Dict = None,
):
    """
    Create animation from pose sequence.
    
    Args:
        poses: [T, J, 3] - Pose sequence
        output_path: Path to save animation (gif/mp4)
        fps: Frames per second
        skeleton_config: Skeleton definition
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        raise ImportError("matplotlib required for animation")
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set axis limits
    all_coords = poses.reshape(-1, 3)
    margin = 0.1
    ax.set_xlim(all_coords[:, 0].min() - margin, all_coords[:, 0].max() + margin)
    ax.set_ylim(all_coords[:, 1].min() - margin, all_coords[:, 1].max() + margin)
    ax.set_zlim(all_coords[:, 2].min() - margin, all_coords[:, 2].max() + margin)
    
    def update(frame):
        ax.clear()
        visualize_skeleton(poses[frame], skeleton_config, ax, title=f'Frame {frame}')
        return ax,
    
    anim = FuncAnimation(fig, update, frames=len(poses), interval=1000/fps, blit=False)
    
    # Save
    if output_path.endswith('.gif'):
        anim.save(output_path, writer='pillow', fps=fps)
    else:
        anim.save(output_path, writer='ffmpeg', fps=fps)
    
    plt.close()
    print(f"Animation saved: {output_path}")


# ============================================================
# Misc Utilities
# ============================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score: float) -> bool:
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta


if __name__ == "__main__":
    print("SignLCM Utils module loaded successfully!")
