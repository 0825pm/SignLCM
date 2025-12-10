"""
Pose Visualization Utilities for SignLCM

Based on SignMamba's plot_videos module.
Visualizes predicted and ground truth poses side by side with DTW alignment.
Uses 2D projection (x, y) for visualization.
"""

import os
import math
import numpy as np
import torch
from typing import Optional, Tuple, List

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: cv2 not available. Video creation disabled.")


# Skeleton structure for 50-joint format
# (start_point, end_point, bone_index)
def getSkeletalModelStructure():
    """
    Get skeleton structure for visualization.
    
    Format: (start_joint_idx, end_joint_idx, bone_type_idx)
    
    Joint layout (50 joints):
    - 0: Neck, 1: Head
    - 2-4: Right arm (RShoulder, RElbow, RWrist)
    - 5-7: Left arm (LShoulder, LElbow, LWrist)
    - 8-28: Right hand (21 joints)
    - 29-49: Left hand (21 joints)
    """
    return (
        # Head
        (0, 1, 0),

        # Left shoulder
        (1, 2, 1),

        # Left arm -> hand
        (2, 3, 2),
        (3, 29, 3),  # Skip wrist, go to hand

        # Right shoulder
        (1, 5, 1),

        # Right arm -> hand
        (5, 6, 2),
        (6, 8, 3),  # Skip wrist, go to hand

        # Right hand - palm (joint 8 is right hand wrist)
        (8, 9, 5),
        (8, 13, 9),
        (8, 17, 13),
        (8, 21, 17),
        (8, 25, 21),

        # Right hand - thumb
        (9, 10, 6),
        (10, 11, 7),
        (11, 12, 8),

        # Right hand - index
        (13, 14, 10),
        (14, 15, 11),
        (15, 16, 12),

        # Right hand - middle
        (17, 18, 14),
        (18, 19, 15),
        (19, 20, 16),

        # Right hand - ring
        (21, 22, 18),
        (22, 23, 19),
        (23, 24, 20),

        # Right hand - pinky
        (25, 26, 22),
        (26, 27, 23),
        (27, 28, 24),

        # Left hand - palm (joint 29 is left hand wrist)
        (29, 30, 5),
        (29, 34, 9),
        (29, 38, 13),
        (29, 42, 17),
        (29, 46, 21),

        # Left hand - thumb
        (30, 31, 6),
        (31, 32, 7),
        (32, 33, 8),

        # Left hand - index
        (34, 35, 10),
        (35, 36, 11),
        (36, 37, 12),

        # Left hand - middle
        (38, 39, 14),
        (39, 40, 15),
        (40, 41, 16),

        # Left hand - ring
        (42, 43, 18),
        (43, 44, 19),
        (44, 45, 20),

        # Left hand - pinky
        (46, 47, 22),
        (47, 48, 23),
        (48, 49, 24),
    )


def get_skeleton_bones(num_joints: int = 50) -> List[Tuple[int, int]]:
    """Get skeleton bones as (start, end) pairs for compatibility."""
    skeleton = getSkeletalModelStructure()
    return [(s[0], s[1]) for s in skeleton]


def draw_line(im, joint1, joint2, c=(0, 0, 255), t=1, width=3):
    """Draw a line (ellipse) between two joints."""
    thresh = -100
    if joint1[0] > thresh and joint1[1] > thresh and joint2[0] > thresh and joint2[1] > thresh:
        center = (int((joint1[0] + joint2[0]) / 2), int((joint1[1] + joint2[1]) / 2))
        length = int(math.sqrt(((joint1[0] - joint2[0]) ** 2) + ((joint1[1] - joint2[1]) ** 2)) / 2)
        angle = math.degrees(math.atan2((joint1[0] - joint2[0]), (joint1[1] - joint2[1])))
        cv2.ellipse(im, center, (width, length), -angle, 0.0, 360.0, c, -1)


def draw_frame_2D(frame, joints_2d, skeleton=None):
    """
    Draw 2D skeleton on frame.
    
    Args:
        frame: np.ndarray - Image frame (H, W, 3)
        joints_2d: np.ndarray - [50, 2] joint positions (x, y)
        skeleton: Optional skeleton structure
    """
    if skeleton is None:
        skeleton = np.array(getSkeletalModelStructure())
    
    # Center offset
    offset = [350, 250]
    
    # Scale and position joints
    joints = joints_2d * 10 * 12 * 2
    joints = joints + np.ones((joints.shape[0], 2)) * offset
    
    # Draw bones
    for j in range(len(skeleton)):
        start_idx = skeleton[j, 0]
        end_idx = skeleton[j, 1]
        
        if start_idx < len(joints) and end_idx < len(joints):
            draw_line(
                frame,
                [joints[start_idx][0], joints[start_idx][1]],
                [joints[end_idx][0], joints[end_idx][1]],
                c=(0, 0, 0),  # Black
                t=1,
                width=1
            )


def plot_video(
    joints: np.ndarray,
    file_path: str,
    video_name: str,
    references: Optional[np.ndarray] = None,
    skip_frames: int = 1,
    sequence_ID: str = "",
    fps: int = 25,
    **kwargs
) -> str:
    """
    Plot 2D skeleton animation video with optional GT reference.
    
    Args:
        joints: [T, D] - Predicted pose sequence
                D=150 (50 joints × 3D) or D=151 (with counter)
                or D=350 (7D format) - will extract xyz
        file_path: Directory to save video
        video_name: Output filename
        references: [T, D] - Optional GT reference sequence
        skip_frames: Frame skip interval
        sequence_ID: Title/identifier for the video
        fps: Frames per second
        
    Returns:
        Full path to saved video
    """
    if not HAS_CV2:
        print("Warning: cv2 not available, skipping video creation")
        return ""
    
    os.makedirs(file_path, exist_ok=True)
    
    # Handle sequence_ID for filename
    if sequence_ID:
        video_file = os.path.join(file_path, f"{sequence_ID.split('.')[0]}.mp4")
    else:
        video_file = os.path.join(file_path, video_name)
    
    # Setup video writer
    actual_fps = fps // skip_frames
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    if references is None:
        video = cv2.VideoWriter(video_file, fourcc, float(actual_fps), (650, 650), True)
    else:
        video = cv2.VideoWriter(video_file, fourcc, float(actual_fps), (1300, 650), True)
    
    # Get skeleton structure
    skeleton = np.array(getSkeletalModelStructure())
    
    num_frames = 0
    for j, frame_joints in enumerate(joints):
        # Skip frames
        if j % skip_frames != 0:
            continue
        
        # Check for padding (if any value is exactly PAD token)
        if np.any(np.isnan(frame_joints)) or np.all(frame_joints == 0):
            continue
        
        # Initialize white frame
        frame = np.ones((650, 650, 3), np.uint8) * 255
        
        # Process joints based on dimension
        D = len(frame_joints)
        
        if D >= 350:
            # 7D format: [T, 350] -> extract xyz from each joint's 7D
            # Each joint: [x, y, z, length, dir_x, dir_y, dir_z]
            frame_joints_7d = frame_joints[:350].reshape(50, 7)
            frame_joints_3d = frame_joints_7d[:, :3]  # Extract xyz
        elif D >= 151:
            # 3D format with counter: [T, 151]
            frame_joints_3d = frame_joints[:150].reshape(50, 3)
        elif D >= 150:
            # 3D format: [T, 150]
            frame_joints_3d = frame_joints[:150].reshape(50, 3)
        else:
            # Assume it's already in some joint format
            num_joints = D // 3
            frame_joints_3d = frame_joints[:num_joints*3].reshape(num_joints, 3)
        
        # Scale joints (multiply by 3 as in original code)
        frame_joints_3d = frame_joints_3d * 3
        
        # Extract 2D (x, y only)
        frame_joints_2d = frame_joints_3d[:, :2]
        
        # Draw skeleton
        draw_frame_2D(frame, frame_joints_2d, skeleton)
        
        # Add label
        cv2.putText(frame, "Predicted Sign Pose", (180, 600), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        # If reference is provided
        if references is not None and j < len(references):
            ref_joints = references[j]
            ref_frame = np.ones((650, 650, 3), np.uint8) * 255
            
            # Process reference joints
            D_ref = len(ref_joints)
            
            if D_ref >= 350:
                ref_joints_7d = ref_joints[:350].reshape(50, 7)
                ref_joints_3d = ref_joints_7d[:, :3]
            elif D_ref >= 151:
                ref_joints_3d = ref_joints[:150].reshape(50, 3)
            elif D_ref >= 150:
                ref_joints_3d = ref_joints[:150].reshape(50, 3)
            else:
                num_joints = D_ref // 3
                ref_joints_3d = ref_joints[:num_joints*3].reshape(num_joints, 3)
            
            ref_joints_3d = ref_joints_3d * 3
            ref_joints_2d = ref_joints_3d[:, :2]
            
            draw_frame_2D(ref_frame, ref_joints_2d, skeleton)
            
            cv2.putText(ref_frame, "Ground Truth Pose", (190, 600),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            # Concatenate frames side by side
            frame = np.concatenate((frame, ref_frame), axis=1)
            
            # Add sequence ID
            if sequence_ID:
                seq_text = f"Sequence ID: {sequence_ID.split('/')[-1]}"
                cv2.putText(frame, seq_text, (150, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        video.write(frame)
        num_frames += 1
    
    video.release()
    
    if num_frames > 0:
        print(f"Video saved: {video_file} ({num_frames} frames)")
    else:
        print(f"Warning: No frames written to {video_file}")
    
    return video_file


def alter_DTW_timing(
    pred_seq: torch.Tensor,
    ref_seq: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Apply DTW to align predicted sequence timing to ground truth.
    
    Args:
        pred_seq: [T_pred, D] - Predicted pose sequence (with counter as last dim)
        ref_seq: [T_gt, D] - Ground truth pose sequence (with counter as last dim)
        
    Returns:
        aligned_pred: [T_gt, D] - Aligned predicted sequence
        ref_seq: [T_gt, D] - Ground truth sequence (trimmed)
        dtw_score: Normalized DTW distance
    """
    # Convert to numpy
    if torch.is_tensor(pred_seq):
        pred_seq_np = pred_seq.cpu().numpy()
    else:
        pred_seq_np = np.array(pred_seq)
    
    if torch.is_tensor(ref_seq):
        ref_seq_np = ref_seq.cpu().numpy()
    else:
        ref_seq_np = np.array(ref_seq)
    
    # Find max counter value to trim sequences
    # Counter is assumed to be the last dimension
    if ref_seq_np.shape[-1] > 150:
        ref_counter = ref_seq_np[:, -1]
        ref_max_idx = np.argmax(ref_counter)
        if ref_max_idx == 0:
            ref_max_idx = 1
        ref_seq_np = ref_seq_np[:ref_max_idx, :]
    
    if pred_seq_np.shape[-1] > 150:
        pred_counter = pred_seq_np[:, -1]
        pred_max_idx = np.argmax(pred_counter)
        if pred_max_idx == 0:
            pred_max_idx = 1
        pred_seq_np = pred_seq_np[:pred_max_idx, :]
    
    # DTW cost function
    def euclidean_norm(x, y):
        return np.sum(np.abs(x - y))
    
    # Use pose dimensions only (exclude counter)
    pose_dim = min(150, pred_seq_np.shape[-1] - 1) if pred_seq_np.shape[-1] > 150 else pred_seq_np.shape[-1]
    
    # Simple DTW implementation
    ref_pose = ref_seq_np[:, :pose_dim]
    pred_pose = pred_seq_np[:, :pose_dim]
    
    T_ref = len(ref_pose)
    T_pred = len(pred_pose)
    
    # Compute DTW matrix
    dtw_matrix = np.full((T_pred + 1, T_ref + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    for i in range(1, T_pred + 1):
        for j in range(1, T_ref + 1):
            cost = euclidean_norm(pred_pose[i-1], ref_pose[j-1])
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],
                dtw_matrix[i, j-1],
                dtw_matrix[i-1, j-1]
            )
    
    # Get DTW score
    dtw_score = dtw_matrix[T_pred, T_ref] / T_ref
    
    # Backtrack to find path
    i, j = T_pred, T_ref
    path_pred = []
    path_ref = []
    
    while i > 0 and j > 0:
        path_pred.append(i - 1)
        path_ref.append(j - 1)
        
        candidates = [
            (dtw_matrix[i-1, j], i-1, j),
            (dtw_matrix[i, j-1], i, j-1),
            (dtw_matrix[i-1, j-1], i-1, j-1)
        ]
        _, i, j = min(candidates, key=lambda x: x[0])
    
    path_pred.reverse()
    path_ref.reverse()
    
    # Align prediction to reference timing
    new_pred_seq = np.zeros_like(ref_seq_np)
    
    skips = 0
    squeeze_frames = []
    
    for idx in range(len(path_ref)):
        pred_idx = path_pred[idx]
        ref_idx = path_ref[idx]
        
        if idx == len(path_ref) - 1:
            break
        
        # Check for consecutive same reference indices
        if idx < len(path_pred) - 1 and path_ref[idx] == path_ref[idx + 1]:
            squeeze_frames.append(pred_seq_np[pred_idx])
        elif idx > 0 and path_ref[idx] == path_ref[idx - 1]:
            # Average squeezed frames
            if squeeze_frames:
                avg_frame = np.mean(squeeze_frames, axis=0)
                new_pred_seq[ref_idx] = avg_frame
                squeeze_frames = []
        else:
            new_pred_seq[ref_idx] = pred_seq_np[pred_idx]
    
    return new_pred_seq, ref_seq_np, dtw_score


def save_comparison_image(
    pred_pose: np.ndarray,
    gt_pose: np.ndarray,
    save_path: str,
    frame_idx: int = 0,
    title: str = "",
    **kwargs
):
    """
    Save a static image comparing predicted and GT poses (2D).
    
    Args:
        pred_pose: [T, D] or [J, 3] - Predicted pose
        gt_pose: [T, D] or [J, 3] - Ground truth pose
        save_path: Path to save image
        frame_idx: Frame index to visualize
        title: Image title
    """
    if not HAS_CV2:
        return
    
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    
    # Get the frame
    if pred_pose.ndim == 2 and pred_pose.shape[1] > 3:
        idx = min(frame_idx, pred_pose.shape[0] - 1)
        pred_frame = pred_pose[idx]
        gt_frame = gt_pose[idx]
    else:
        pred_frame = pred_pose.flatten()
        gt_frame = gt_pose.flatten()
    
    # Create frames
    pred_img = np.ones((650, 650, 3), np.uint8) * 255
    gt_img = np.ones((650, 650, 3), np.uint8) * 255
    
    skeleton = np.array(getSkeletalModelStructure())
    
    # Process prediction
    D = len(pred_frame)
    if D >= 350:
        pred_3d = pred_frame[:350].reshape(50, 7)[:, :3]
    elif D >= 150:
        pred_3d = pred_frame[:150].reshape(50, 3)
    else:
        num_j = D // 3
        pred_3d = pred_frame[:num_j*3].reshape(num_j, 3)
    
    pred_2d = (pred_3d * 3)[:, :2]
    draw_frame_2D(pred_img, pred_2d, skeleton)
    cv2.putText(pred_img, "Prediction", (250, 600), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Process GT
    D_gt = len(gt_frame)
    if D_gt >= 350:
        gt_3d = gt_frame[:350].reshape(50, 7)[:, :3]
    elif D_gt >= 150:
        gt_3d = gt_frame[:150].reshape(50, 3)
    else:
        num_j = D_gt // 3
        gt_3d = gt_frame[:num_j*3].reshape(num_j, 3)
    
    gt_2d = (gt_3d * 3)[:, :2]
    draw_frame_2D(gt_img, gt_2d, skeleton)
    cv2.putText(gt_img, "Ground Truth", (230, 600), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Concatenate
    combined = np.concatenate((pred_img, gt_img), axis=1)
    
    # Add title
    if title:
        cv2.putText(combined, title, (150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    cv2.imwrite(save_path, combined)
    print(f"Image saved: {save_path}")


if __name__ == "__main__":
    print("plot_videos module loaded successfully!")
    print(f"OpenCV available: {HAS_CV2}")
    
    # Test skeleton structure
    skeleton = getSkeletalModelStructure()
    print(f"Skeleton has {len(skeleton)} bones")
    
    # Test with dummy data
    if HAS_CV2:
        T, J = 50, 50
        pred = np.random.randn(T, J * 3 + 1) * 0.1  # With counter
        gt = np.random.randn(T, J * 3 + 1) * 0.1
        
        # Test DTW
        aligned, gt_out, score = alter_DTW_timing(
            torch.tensor(pred), 
            torch.tensor(gt)
        )
        print(f"DTW score: {score:.4f}")
        print(f"Aligned shape: {aligned.shape}")
