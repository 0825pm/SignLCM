"""
Sign-IDD Style 4D Bone Transform

Based on Sign-IDD paper: https://github.com/NaVi-start/Sign-IDD

Converts:
- Input:  [B, T, 150] = 50 joints × 3 (xyz)
- Output: [B, T, 350] = 50 joints × 7 (xyz + bone_length + bone_direction)

Each joint's 7D representation:
- child_xyz (3D): Original joint position
- bone_length (1D): Distance from parent to child
- bone_direction (3D): Normalized direction from parent to child

Skeleton Structure (SignMamba compatible):
- Body: 8 joints (0-7)
- RHand: 21 joints (8-28)
- LHand: 21 joints (29-49)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional


# ============================================
# Skeleton Structure
# ============================================

def getSkeletalModelStructure() -> Tuple[Tuple[int, int], ...]:
    """
    Get skeleton structure for SignMamba 50-joint format.
    Returns tuple of (parent_idx, child_idx) pairs.
    
    Each joint needs a parent for the 7D bone calculation.
    For root joints (no parent), we use self-reference.
    
    Joint Layout:
    - 0: Neck (root - self reference)
    - 1: Head
    - 2: RShoulder, 3: RElbow, 4: RWrist
    - 5: LShoulder, 6: LElbow, 7: LWrist
    - 8-28: RHand (21 joints, wrist at 8)
    - 29-49: LHand (21 joints, wrist at 29)
    """
    skeleton = []
    
    # === Body (8 joints: 0-7) ===
    skeleton.append((0, 0))   # 0: Neck - root (self-reference)
    skeleton.append((0, 1))   # 1: Head <- Neck
    skeleton.append((0, 2))   # 2: RShoulder <- Neck
    skeleton.append((2, 3))   # 3: RElbow <- RShoulder
    skeleton.append((3, 4))   # 4: RWrist <- RElbow
    skeleton.append((0, 5))   # 5: LShoulder <- Neck
    skeleton.append((5, 6))   # 6: LElbow <- LShoulder
    skeleton.append((6, 7))   # 7: LWrist <- LElbow
    
    # === Right Hand (21 joints: 8-28) ===
    skeleton.append((4, 8))   # 8: RHandWrist <- RWrist
    
    # Thumb (joints 9-12)
    skeleton.append((8, 9))
    skeleton.append((9, 10))
    skeleton.append((10, 11))
    skeleton.append((11, 12))
    
    # Index (joints 13-16)
    skeleton.append((8, 13))
    skeleton.append((13, 14))
    skeleton.append((14, 15))
    skeleton.append((15, 16))
    
    # Middle (joints 17-20)
    skeleton.append((8, 17))
    skeleton.append((17, 18))
    skeleton.append((18, 19))
    skeleton.append((19, 20))
    
    # Ring (joints 21-24)
    skeleton.append((8, 21))
    skeleton.append((21, 22))
    skeleton.append((22, 23))
    skeleton.append((23, 24))
    
    # Pinky (joints 25-28)
    skeleton.append((8, 25))
    skeleton.append((25, 26))
    skeleton.append((26, 27))
    skeleton.append((27, 28))
    
    # === Left Hand (21 joints: 29-49) ===
    skeleton.append((7, 29))   # 29: LHandWrist <- LWrist
    
    # Thumb (joints 30-33)
    skeleton.append((29, 30))
    skeleton.append((30, 31))
    skeleton.append((31, 32))
    skeleton.append((32, 33))
    
    # Index (joints 34-37)
    skeleton.append((29, 34))
    skeleton.append((34, 35))
    skeleton.append((35, 36))
    skeleton.append((36, 37))
    
    # Middle (joints 38-41)
    skeleton.append((29, 38))
    skeleton.append((38, 39))
    skeleton.append((39, 40))
    skeleton.append((40, 41))
    
    # Ring (joints 42-45)
    skeleton.append((29, 42))
    skeleton.append((42, 43))
    skeleton.append((43, 44))
    skeleton.append((44, 45))
    
    # Pinky (joints 46-49)
    skeleton.append((29, 46))
    skeleton.append((46, 47))
    skeleton.append((47, 48))
    skeleton.append((48, 49))
    
    return tuple(skeleton)


# Skeleton constant for external use
PHOENIX_SKELETON = getSkeletalModelStructure()


# ============================================
# ID Transform Functions
# ============================================

def ID(trg: torch.Tensor) -> torch.Tensor:
    """
    Convert 3D joints to 7D representation (Sign-IDD style).
    
    Args:
        trg: [B, T, 150] - 50 joints × 3D xyz
        
    Returns:
        trg_7d: [B, T, 350] - 50 joints × 7D (xyz + length + direction)
    """
    B, T, D = trg.shape
    assert D == 150, f"Expected 150D input (50 joints × 3), got {D}D"
    
    # Reshape to [B, T, 50, 3]
    trg_reshaped = trg.view(B, T, 50, 3)
    
    # Split into list of [B, T, 3] tensors
    trg_list = [trg_reshaped[:, :, i, :] for i in range(50)]
    
    # Get skeleton structure
    skeletons = getSkeletalModelStructure()
    
    # Build 7D representation for each joint
    result_list = []
    for parent_idx, child_idx in skeletons:
        parent_pos = trg_list[parent_idx]  # [B, T, 3]
        child_pos = trg_list[child_idx]    # [B, T, 3]
        
        # Bone vector: parent -> child
        bone_vec = parent_pos - child_pos  # [B, T, 3]
        
        # Bone length
        bone_length = torch.norm(bone_vec, p=2, dim=2, keepdim=True)  # [B, T, 1]
        
        # Bone direction (normalized)
        eps = torch.finfo(bone_length.dtype).tiny
        bone_direction = bone_vec / (bone_length + eps)  # [B, T, 3]
        
        # Concatenate: [child_xyz(3), length(1), direction(3)] = 7D
        joint_7d = torch.cat([child_pos, bone_length, bone_direction], dim=2)  # [B, T, 7]
        result_list.append(joint_7d)
    
    # Stack and reshape: [B, T, 50, 7] -> [B, T, 350]
    trg_7d = torch.stack(result_list, dim=2)  # [B, T, 50, 7]
    trg_7d = trg_7d.reshape(B, T, 50 * 7)  # [B, T, 350]
    
    return trg_7d


def ID_inverse(trg_7d: torch.Tensor) -> torch.Tensor:
    """
    Convert 7D representation back to 3D joints.
    
    Args:
        trg_7d: [B, T, 350] - 50 joints × 7D
        
    Returns:
        trg: [B, T, 150] - 50 joints × 3D xyz
    """
    B, T, D = trg_7d.shape
    assert D == 350, f"Expected 350D input (50 joints × 7), got {D}D"
    
    # Reshape to [B, T, 50, 7]
    trg_7d_reshaped = trg_7d.view(B, T, 50, 7)
    
    # Extract xyz (first 3 dimensions of each joint)
    trg_xyz = trg_7d_reshaped[:, :, :, :3]  # [B, T, 50, 3]
    
    # Reshape to [B, T, 150]
    trg = trg_xyz.reshape(B, T, 150)
    
    return trg


# ============================================
# BoneTransform Class (Main Interface)
# ============================================

class BoneTransform(nn.Module):
    """
    Sign-IDD style bone transform as nn.Module.
    
    Converts between:
    - 3D joints: [B, T, 150] (50 joints × 3)
    - 7D representation: [B, T, 350] (50 joints × 7)
    
    Compatible with SignLCM dataset.py interface.
    """
    
    def __init__(self, num_joints: int = 50, **kwargs):
        """
        Initialize BoneTransform.
        
        Args:
            num_joints: Number of joints (default: 50)
            **kwargs: Ignored for compatibility
        """
        super().__init__()
        
        self.num_joints = num_joints
        self.skeleton = getSkeletalModelStructure()
        
        # Dimensions
        self.input_dim = num_joints * 3   # 150
        self.output_dim = num_joints * 7  # 350
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert 3D joints to 7D representation."""
        return ID(x)
    
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Convert 7D representation back to 3D joints."""
        return ID_inverse(x)
    
    # Alias methods for compatibility
    def joints_to_bones(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward."""
        return self.forward(x)
    
    def bones_to_joints(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for inverse."""
        return self.inverse(x)
    
    def joints_to_7d(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward."""
        return self.forward(x)
    
    def to_3d(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for inverse."""
        return self.inverse(x)


# Alias for backward compatibility
IDTransform = BoneTransform


# ============================================
# Body/Hand Split Functions
# ============================================

def split_body_hands_7d(
    x: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split 7D representation into body and hand components.
    
    Args:
        x: [B, T, 350] - 50 joints × 7D
        
    Returns:
        body: [B, T, 56] - 8 body joints × 7D
        rhand: [B, T, 147] - 21 rhand joints × 7D
        lhand: [B, T, 147] - 21 lhand joints × 7D
    """
    B, T, D = x.shape
    assert D == 350, f"Expected 350D input, got {D}D"
    
    # Reshape to [B, T, 50, 7]
    x_reshaped = x.view(B, T, 50, 7)
    
    # Split by joint indices
    body = x_reshaped[:, :, :8, :].reshape(B, T, -1)     # [B, T, 56]
    rhand = x_reshaped[:, :, 8:29, :].reshape(B, T, -1)  # [B, T, 147]
    lhand = x_reshaped[:, :, 29:, :].reshape(B, T, -1)   # [B, T, 147]
    
    return body, rhand, lhand


def merge_body_hands_7d(
    body: torch.Tensor,
    rhand: torch.Tensor,
    lhand: torch.Tensor
) -> torch.Tensor:
    """
    Merge body and hand components back to full 7D representation.
    
    Args:
        body: [B, T, 56] - 8 body joints × 7D
        rhand: [B, T, 147] - 21 rhand joints × 7D
        lhand: [B, T, 147] - 21 lhand joints × 7D
        
    Returns:
        x: [B, T, 350] - 50 joints × 7D
    """
    B, T = body.shape[:2]
    
    # Reshape
    body_7d = body.view(B, T, 8, 7)
    rhand_7d = rhand.view(B, T, 21, 7)
    lhand_7d = lhand.view(B, T, 21, 7)
    
    # Concatenate
    x_7d = torch.cat([body_7d, rhand_7d, lhand_7d], dim=2)  # [B, T, 50, 7]
    
    return x_7d.reshape(B, T, 350)


def split_body_hands_3d(
    x: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split 3D joints into body and hand components.
    
    Args:
        x: [B, T, 150] - 50 joints × 3D
        
    Returns:
        body: [B, T, 24] - 8 body joints × 3D
        rhand: [B, T, 63] - 21 rhand joints × 3D
        lhand: [B, T, 63] - 21 lhand joints × 3D
    """
    B, T, D = x.shape
    assert D == 150, f"Expected 150D input, got {D}D"
    
    # Reshape to [B, T, 50, 3]
    x_reshaped = x.view(B, T, 50, 3)
    
    # Split by joint indices
    body = x_reshaped[:, :, :8, :].reshape(B, T, -1)     # [B, T, 24]
    rhand = x_reshaped[:, :, 8:29, :].reshape(B, T, -1)  # [B, T, 63]
    lhand = x_reshaped[:, :, 29:, :].reshape(B, T, -1)   # [B, T, 63]
    
    return body, rhand, lhand


# ============================================
# BoneLoss Class
# ============================================

class BoneLoss(nn.Module):
    """
    Bone-aware loss for Sign-IDD 7D representation.
    
    Components:
    - Position loss (xyz)
    - Direction loss (bone direction cosine similarity)
    - Length loss (bone length)
    - Velocity loss (temporal smoothness)
    """
    
    def __init__(
        self,
        position_weight: float = 1.0,
        direction_weight: float = 1.0,
        length_weight: float = 0.5,
        velocity_weight: float = 0.1,
    ):
        super().__init__()
        self.position_weight = position_weight
        self.direction_weight = direction_weight
        self.length_weight = length_weight
        self.velocity_weight = velocity_weight
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute bone loss.
        
        Args:
            pred: [B, T, 350] - predicted 7D joints
            target: [B, T, 350] - target 7D joints
            mask: [B, T] or [B, T, 1] - valid frame mask
            
        Returns:
            loss: total loss
            loss_dict: dictionary of individual losses
        """
        B, T, D = pred.shape
        
        # Handle mask
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(-1)
            valid_count = mask.sum() * 50 + 1e-8  # per joint
        else:
            mask = torch.ones(B, T, 1, device=pred.device)
            valid_count = B * T * 50
        
        # Reshape to [B, T, 50, 7]
        pred_7d = pred.view(B, T, 50, 7)
        target_7d = target.view(B, T, 50, 7)
        
        # Expand mask for joints: [B, T, 1] -> [B, T, 50, 1]
        mask_expanded = mask.unsqueeze(2).expand(-1, -1, 50, -1)
        
        # 1. Position loss (xyz: indices 0-2)
        pred_pos = pred_7d[..., :3]
        target_pos = target_7d[..., :3]
        pos_diff = (pred_pos - target_pos) * mask_expanded
        pos_loss = (pos_diff ** 2).sum() / valid_count
        
        # 2. Length loss (index 3)
        pred_len = pred_7d[..., 3:4]
        target_len = target_7d[..., 3:4]
        len_diff = (pred_len - target_len) * mask_expanded[..., :1]
        len_loss = (len_diff ** 2).sum() / (valid_count / 3)
        
        # 3. Direction loss (indices 4-6, cosine similarity)
        pred_dir = pred_7d[..., 4:7]
        target_dir = target_7d[..., 4:7]
        
        cos_sim = F.cosine_similarity(pred_dir, target_dir, dim=-1)  # [B, T, 50]
        dir_loss = ((1 - cos_sim) * mask.squeeze(-1).unsqueeze(-1)).sum() / (valid_count / 3)
        
        # 4. Velocity loss
        vel_loss = torch.tensor(0.0, device=pred.device)
        if self.velocity_weight > 0:
            pred_vel = pred[:, 1:, :] - pred[:, :-1, :]
            target_vel = target[:, 1:, :] - target[:, :-1, :]
            vel_loss = F.mse_loss(pred_vel, target_vel)
        
        # Total loss
        loss = (
            self.position_weight * pos_loss +
            self.length_weight * len_loss +
            self.direction_weight * dir_loss +
            self.velocity_weight * vel_loss
        )
        
        loss_dict = {
            'loss': loss.item(),
            'position': pos_loss.item(),
            'length': len_loss.item(),
            'direction': dir_loss.item(),
            'velocity': vel_loss.item(),
        }
        
        return loss, loss_dict


# ============================================
# Testing
# ============================================

def test_bone_transform():
    """Test all bone transform functions."""
    print("=" * 60)
    print("Testing Sign-IDD Style Bone Transform")
    print("=" * 60)
    
    # Create dummy data
    B, T = 2, 10
    joints_3d = torch.randn(B, T, 150)
    
    print(f"\n[1] Input shape: {joints_3d.shape}")
    
    # Test ID transform
    print("\n[2] Testing ID() function...")
    joints_7d = ID(joints_3d)
    print(f"    ID: {joints_3d.shape} -> {joints_7d.shape}")
    assert joints_7d.shape == (B, T, 350), "ID output shape mismatch!"
    print("    ✓ ID() passed")
    
    # Test ID_inverse
    print("\n[3] Testing ID_inverse() function...")
    joints_3d_recon = ID_inverse(joints_7d)
    print(f"    ID_inverse: {joints_7d.shape} -> {joints_3d_recon.shape}")
    assert joints_3d_recon.shape == (B, T, 150), "ID_inverse output shape mismatch!"
    
    recon_error = (joints_3d - joints_3d_recon).abs().mean()
    print(f"    Reconstruction error: {recon_error:.8f}")
    assert recon_error < 1e-6, "Reconstruction error too high!"
    print("    ✓ ID_inverse() passed")
    
    # Test BoneTransform class
    print("\n[4] Testing BoneTransform class...")
    transform = BoneTransform(num_joints=50)
    print(f"    Input dim: {transform.input_dim}")
    print(f"    Output dim: {transform.output_dim}")
    
    out = transform(joints_3d)
    assert out.shape == (B, T, 350), "BoneTransform output shape mismatch!"
    
    recon = transform.inverse(out)
    assert recon.shape == (B, T, 150), "BoneTransform inverse shape mismatch!"
    print("    ✓ BoneTransform class passed")
    
    # Test body/hand split
    print("\n[5] Testing body/hand split (7D)...")
    body, rhand, lhand = split_body_hands_7d(joints_7d)
    print(f"    Body:  {body.shape} (8 joints × 7 = 56)")
    print(f"    RHand: {rhand.shape} (21 joints × 7 = 147)")
    print(f"    LHand: {lhand.shape} (21 joints × 7 = 147)")
    
    assert body.shape == (B, T, 56), "Body shape mismatch!"
    assert rhand.shape == (B, T, 147), "RHand shape mismatch!"
    assert lhand.shape == (B, T, 147), "LHand shape mismatch!"
    
    total = body.shape[-1] + rhand.shape[-1] + lhand.shape[-1]
    print(f"    Sum: {total} (should be 350)")
    assert total == 350, "Total dimension mismatch!"
    
    # Test merge
    merged = merge_body_hands_7d(body, rhand, lhand)
    merge_error = (joints_7d - merged).abs().mean()
    print(f"    Merge error: {merge_error:.8f}")
    assert merge_error < 1e-6, "Merge error too high!"
    print("    ✓ Body/Hand split passed")
    
    # Test body/hand split (3D)
    print("\n[6] Testing body/hand split (3D)...")
    body3d, rhand3d, lhand3d = split_body_hands_3d(joints_3d)
    print(f"    Body:  {body3d.shape} (8 joints × 3 = 24)")
    print(f"    RHand: {rhand3d.shape} (21 joints × 3 = 63)")
    print(f"    LHand: {lhand3d.shape} (21 joints × 3 = 63)")
    
    total3d = body3d.shape[-1] + rhand3d.shape[-1] + lhand3d.shape[-1]
    assert total3d == 150, "3D total dimension mismatch!"
    print("    ✓ 3D Body/Hand split passed")
    
    # Test BoneLoss
    print("\n[7] Testing BoneLoss...")
    loss_fn = BoneLoss()
    pred = joints_7d + torch.randn_like(joints_7d) * 0.1  # Add noise
    loss, loss_dict = loss_fn(pred, joints_7d)
    print(f"    Loss: {loss.item():.4f}")
    print(f"    Components: {loss_dict}")
    print("    ✓ BoneLoss passed")
    
    # Test skeleton
    print("\n[8] Testing skeleton structure...")
    skeleton = getSkeletalModelStructure()
    print(f"    Total entries: {len(skeleton)} (should be 50)")
    assert len(skeleton) == 50, "Skeleton length mismatch!"
    print("    ✓ Skeleton structure passed")
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    test_bone_transform()
