"""
SPL (Semantic Pose Learning) Decoder Module

Based on SignMamba's tpc_merge.py implementation.
Predicts joints in kinematic tree order (parent → child).

Key Idea:
- Each joint is predicted conditioned on its parent joint(s)
- Follows skeletal hierarchy for anatomically consistent poses
- Especially effective for hands with 5-finger chains

For 7D representation:
- Root joint: 3D position
- Other joints: 7D (direction_x, y, z, length, quat_w, x, y, z) or similar
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


# =============================================================================
# Skeleton Definitions for Sign Language (Body + Hands)
# =============================================================================

# Body skeleton (8 joints): neck-centric
# Format: [(parent_idx, child_idx, name), ...]
# -1 means root (no parent)
SIGN_BODY_SKELETON = [
    # Layer 0: Root
    [(-1, 0, "neck")],
    # Layer 1: From neck
    [(0, 1, "head"), (0, 2, "r_shoulder"), (0, 5, "l_shoulder")],
    # Layer 2: Arms
    [(2, 3, "r_elbow"), (5, 6, "l_elbow")],
    # Layer 3: Wrists  
    [(3, 4, "r_wrist"), (6, 7, "l_wrist")],
]

# Hand skeleton (21 joints): wrist-centric
SIGN_HAND_SKELETON = [
    # Layer 0: Wrist (root)
    [(-1, 0, "wrist")],
    # Layer 1: Base of each finger
    [(0, 1, "thumb0"), (0, 5, "index0"), (0, 9, "middle0"), (0, 13, "ring0"), (0, 17, "pinky0")],
    # Layer 2: First joint
    [(1, 2, "thumb1"), (5, 6, "index1"), (9, 10, "middle1"), (13, 14, "ring1"), (17, 18, "pinky1")],
    # Layer 3: Second joint
    [(2, 3, "thumb2"), (6, 7, "index2"), (10, 11, "middle2"), (14, 15, "ring2"), (18, 19, "pinky2")],
    # Layer 4: Fingertips
    [(3, 4, "thumb3"), (7, 8, "index3"), (11, 12, "middle3"), (15, 16, "ring3"), (19, 20, "pinky3")],
]


def build_kinematic_tree(skeleton: List[List[Tuple]]) -> Tuple[Dict, List[int]]:
    """
    Build kinematic tree from skeleton definition.
    
    Returns:
        indexed_skeleton: {joint_idx: [parent_indices, joint_idx, name]}
        prediction_order: List of joint indices in prediction order
    """
    # Build tree: {child_idx: ([parent_indices], name)}
    kinematic_tree = {}
    for layer in skeleton:
        for entry in layer:
            parent_idx, child_idx, name = entry
            parent_list = [parent_idx] if parent_idx >= 0 else []
            kinematic_tree[child_idx] = (parent_list, name)
    
    # Prediction order (topological sort - parents before children)
    num_joints = max(kinematic_tree.keys()) + 1
    prediction_order = list(range(num_joints))
    
    # Build indexed skeleton
    indexed_skeleton = {}
    for joint_idx in prediction_order:
        parent_indices, name = kinematic_tree[joint_idx]
        indexed_skeleton[joint_idx] = [parent_indices, joint_idx, name]
    
    return indexed_skeleton, prediction_order


# =============================================================================
# SP Block: Single Joint Predictor
# =============================================================================

class SPBlock(nn.Module):
    """
    Single-joint predictor block.
    
    Predicts one joint given hidden features and parent joint outputs.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        layers = []
        # First layer
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden_size, output_size))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, input_size] - Concatenation of hidden feat and parent joints
        Returns:
            [B, T, output_size] - Predicted joint
        """
        return self.net(x)


# =============================================================================
# SPL: Semantic Pose Learning Module
# =============================================================================

class SPL(nn.Module):
    """
    Semantic Pose Learning module.
    
    Predicts all joints in kinematic tree order, where each joint
    is conditioned on its parent joint(s).
    
    Args:
        input_size: Hidden feature dimension
        hidden_size: MLP hidden dimension
        joint_size: Output size per joint (3 for 3D, 7 for 7D)
        num_layers: Number of MLP layers per joint predictor
        skeleton_type: 'body' or 'hand'
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        joint_size: int = 7,
        num_layers: int = 3,
        skeleton_type: str = 'body',
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.joint_size = joint_size
        self.skeleton_type = skeleton_type
        
        # Select skeleton
        if skeleton_type == 'body':
            skeleton = SIGN_BODY_SKELETON
            self.num_joints = 8
        elif skeleton_type == 'hand':
            skeleton = SIGN_HAND_SKELETON
            self.num_joints = 21
        else:
            raise ValueError(f"Unknown skeleton type: {skeleton_type}")
        
        # Build kinematic tree
        self.indexed_skeleton, self.prediction_order = build_kinematic_tree(skeleton)
        
        # Create joint predictors
        self.joint_predictors = nn.ModuleList()
        for joint_idx in self.prediction_order:
            parent_indices = self.indexed_skeleton[joint_idx][0]
            num_parents = len(parent_indices)
            
            # Input: hidden features + parent joint outputs
            predictor_input_size = input_size + joint_size * num_parents
            
            self.joint_predictors.append(
                SPBlock(
                    input_size=predictor_input_size,
                    hidden_size=hidden_size,
                    output_size=joint_size,
                    num_layers=num_layers,
                    dropout=dropout,
                )
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict all joints following kinematic tree order.
        
        Args:
            x: [B, T, input_size] - Hidden features for each timestep
            
        Returns:
            [B, T, num_joints * joint_size] - All joints concatenated
        """
        B, T, D = x.shape
        
        # Store predicted joints
        joint_outputs = {}  # {joint_idx: [B, T, joint_size]}
        
        for i, joint_idx in enumerate(self.prediction_order):
            parent_indices = self.indexed_skeleton[joint_idx][0]
            
            # Build input: hidden features + parent joints
            if parent_indices:
                parent_features = torch.cat(
                    [joint_outputs[p] for p in parent_indices],
                    dim=-1
                )  # [B, T, num_parents * joint_size]
                x_input = torch.cat([x, parent_features], dim=-1)
            else:
                x_input = x
            
            # Predict this joint
            joint_outputs[joint_idx] = self.joint_predictors[i](x_input)
        
        # Concatenate all joints in order
        all_joints = torch.cat(
            [joint_outputs[j] for j in self.prediction_order],
            dim=-1
        )  # [B, T, num_joints * joint_size]
        
        return all_joints


# =============================================================================
# SPL Decoder: Full Body + Hands
# =============================================================================

class SPLDecoder(nn.Module):
    """
    SPL-based decoder for full body pose (body + two hands).
    
    Splits hidden features into 3 parts and applies SPL to each.
    
    Architecture:
        hidden [B, T, H] 
        → split into 3 parts [B, T, H//3] each
        → body_spl → [B, T, 8*joint_size]
        → rhand_spl → [B, T, 21*joint_size]
        → lhand_spl → [B, T, 21*joint_size]
        → concat → [B, T, 50*joint_size]
    """
    
    def __init__(
        self,
        hidden_dim: int = 512,
        joint_size: int = 7,
        spl_hidden: int = 256,
        spl_layers: int = 3,
        dropout: float = 0.1,
        use_spatial_interaction: bool = True,
        spatial_heads: int = 4,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension from transformer
            joint_size: Output dimension per joint (7 for 7D, 3 for 3D)
            spl_hidden: Hidden dimension for SPL MLPs
            spl_layers: Number of layers in each SPL predictor
            dropout: Dropout rate
            use_spatial_interaction: Whether to use spatial transformer before SPL
            spatial_heads: Number of attention heads for spatial interaction
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.joint_size = joint_size
        self.num_body_joints = 8
        self.num_hand_joints = 21
        self.num_total_joints = 50  # 8 + 21 + 21
        
        # Split projection: [B, T, H] → [B, T, 3*H]
        self.split_proj = nn.Linear(hidden_dim, hidden_dim * 3)
        
        # Spatial position embedding for body/rhand/lhand
        self.spatial_pos_emb = nn.Parameter(torch.zeros(1, 3, hidden_dim))
        nn.init.normal_(self.spatial_pos_emb, std=0.02)
        
        # Optional spatial interaction (inter-part attention)
        self.use_spatial_interaction = use_spatial_interaction
        if use_spatial_interaction:
            self.spatial_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=spatial_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.spatial_norm = nn.LayerNorm(hidden_dim)
            self.spatial_ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout),
            )
            self.spatial_ffn_norm = nn.LayerNorm(hidden_dim)
        
        # SPL heads for each body part
        self.body_spl = SPL(
            input_size=hidden_dim,
            hidden_size=spl_hidden,
            joint_size=joint_size,
            num_layers=spl_layers,
            skeleton_type='body',
            dropout=dropout,
        )
        
        self.rhand_spl = SPL(
            input_size=hidden_dim,
            hidden_size=spl_hidden,
            joint_size=joint_size,
            num_layers=spl_layers,
            skeleton_type='hand',
            dropout=dropout,
        )
        
        self.lhand_spl = SPL(
            input_size=hidden_dim,
            hidden_size=spl_hidden,
            joint_size=joint_size,
            num_layers=spl_layers,
            skeleton_type='hand',
            dropout=dropout,
        )
        
        # Output dimension
        self.output_dim = self.num_total_joints * joint_size  # 50 * 7 = 350
    
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Decode hidden features to full body pose using SPL.
        
        Args:
            hidden: [B, T, hidden_dim] - Transformer decoder output
            
        Returns:
            pose: [B, T, 50*joint_size] - Full body pose
        """
        B, T, H = hidden.shape
        
        # [A] Split Projection: [B, T, H] → [B, T, 3*H]
        split_feat = self.split_proj(hidden)
        
        # [B] Reshape for spatial processing: [B*T, 3, H]
        split_feat = split_feat.view(B * T, 3, H)
        split_feat = split_feat + self.spatial_pos_emb
        
        # [C] Spatial Interaction (optional)
        if self.use_spatial_interaction:
            # Self-attention among body/rhand/lhand
            attn_out, _ = self.spatial_attn(
                split_feat, split_feat, split_feat
            )  # [B*T, 3, H]
            split_feat = self.spatial_norm(split_feat + attn_out)
            
            # FFN
            ffn_out = self.spatial_ffn(split_feat)
            split_feat = self.spatial_ffn_norm(split_feat + ffn_out)
        
        # [D] Reshape back: [B*T, 3, H] → [B, T, 3, H]
        split_feat = split_feat.view(B, T, 3, H)
        
        # [E] Extract parts
        body_feat = split_feat[:, :, 0, :]   # [B, T, H]
        rhand_feat = split_feat[:, :, 1, :]  # [B, T, H]
        lhand_feat = split_feat[:, :, 2, :]  # [B, T, H]
        
        # [F] SPL Decoding
        body_pose = self.body_spl(body_feat)    # [B, T, 8*joint_size]
        rhand_pose = self.rhand_spl(rhand_feat)  # [B, T, 21*joint_size]
        lhand_pose = self.lhand_spl(lhand_feat)  # [B, T, 21*joint_size]
        
        # [G] Concatenate: body + rhand + lhand
        full_pose = torch.cat([body_pose, rhand_pose, lhand_pose], dim=-1)
        # [B, T, (8+21+21)*joint_size] = [B, T, 350]
        
        return full_pose


# =============================================================================
# SPL-Enhanced Length-Aware Decoder
# =============================================================================

class SPLLengthAwareDecoder(nn.Module):
    """
    Length-Aware Decoder with SPL output head.
    
    Combines transformer cross-attention with SPL-based pose regression.
    
    Architecture:
        z [B, K, latent] 
        → Transformer cross-attention 
        → [B, T, hidden]
        → SPLDecoder 
        → [B, T, 350]
    """
    
    def __init__(
        self,
        output_dim: int = 350,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        num_latent_tokens: int = 8,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 500,
        # SPL parameters
        joint_size: int = 7,
        spl_hidden: int = 256,
        spl_layers: int = 3,
        use_spatial_interaction: bool = True,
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
        
        # Learnable temporal queries (interpolated for different lengths)
        self.temporal_queries = nn.Parameter(
            torch.randn(1, max_seq_len, hidden_dim) * 0.02
        )
        
        # Positional encoding
        self.register_buffer(
            'pos_encoding',
            self._create_sinusoidal_encoding(max_seq_len, hidden_dim)
        )
        
        # Transformer decoder layers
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
        
        # SPL output head
        self.spl_decoder = SPLDecoder(
            hidden_dim=hidden_dim,
            joint_size=joint_size,
            spl_hidden=spl_hidden,
            spl_layers=spl_layers,
            dropout=dropout,
            use_spatial_interaction=use_spatial_interaction,
        )
    
    def _create_sinusoidal_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create sinusoidal positional encoding."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, max_len, d_model]
    
    def _get_temporal_queries(
        self, 
        batch_size: int, 
        target_length: int, 
        device: torch.device
    ) -> torch.Tensor:
        """Get temporal queries for target length via interpolation."""
        if target_length == self.max_seq_len:
            queries = self.temporal_queries
        else:
            queries = self.temporal_queries.transpose(1, 2)  # [1, H, max_len]
            queries = F.interpolate(
                queries, 
                size=target_length, 
                mode='linear', 
                align_corners=True
            )
            queries = queries.transpose(1, 2)  # [1, target_len, H]
        
        # Add positional encoding
        if target_length <= self.max_seq_len:
            pos = self.pos_encoding[:, :target_length, :]
        else:
            # Extend positional encoding if needed
            pos = self._create_sinusoidal_encoding(
                target_length, self.hidden_dim
            ).to(device)
        
        queries = queries + pos
        return queries.expand(batch_size, -1, -1)
    
    def forward(
        self,
        z: torch.Tensor,
        target_length: int,
        output_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent tokens to pose sequence using SPL.
        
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
        
        # Get temporal queries
        tgt = self._get_temporal_queries(B, target_length, device)
        
        # Padding mask
        tgt_key_padding_mask = None
        if output_mask is not None:
            if output_mask.dim() == 3:
                output_mask = output_mask.squeeze(-1)
            tgt_key_padding_mask = ~output_mask.bool()
        
        # Transformer decoding
        hidden = self.transformer(
            tgt=tgt,
            memory=memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )  # [B, target_length, hidden]
        
        # SPL decoding
        output = self.spl_decoder(hidden)  # [B, target_length, 350]
        
        return output


# =============================================================================
# Factory Function
# =============================================================================

def create_spl_decoder(config: Dict) -> SPLLengthAwareDecoder:
    """Create SPL decoder from config."""
    return SPLLengthAwareDecoder(
        output_dim=config.get('output_dim', 350),
        hidden_dim=config.get('hidden_dim', 512),
        latent_dim=config.get('latent_dim', 256),
        num_latent_tokens=config.get('num_latent_tokens', 8),
        num_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.1),
        max_seq_len=config.get('max_seq_len', 500),
        joint_size=config.get('joint_size', 7),
        spl_hidden=config.get('spl_hidden', 256),
        spl_layers=config.get('spl_layers', 3),
        use_spatial_interaction=config.get('use_spatial_interaction', True),
    )


if __name__ == "__main__":
    # Test SPL
    print("Testing SPL module...")
    
    B, T, H = 2, 100, 512
    K = 8
    latent_dim = 256
    
    # Test SPL for body
    body_spl = SPL(input_size=H, joint_size=7, skeleton_type='body')
    x = torch.randn(B, T, H)
    body_out = body_spl(x)
    print(f"Body SPL: input {x.shape} → output {body_out.shape}")  # [2, 100, 56]
    
    # Test SPL for hand
    hand_spl = SPL(input_size=H, joint_size=7, skeleton_type='hand')
    hand_out = hand_spl(x)
    print(f"Hand SPL: input {x.shape} → output {hand_out.shape}")  # [2, 100, 147]
    
    # Test SPL Decoder
    spl_decoder = SPLDecoder(hidden_dim=H, joint_size=7)
    hidden = torch.randn(B, T, H)
    pose_out = spl_decoder(hidden)
    print(f"SPL Decoder: input {hidden.shape} → output {pose_out.shape}")  # [2, 100, 350]
    
    # Test full SPL Length-Aware Decoder
    decoder = SPLLengthAwareDecoder(
        output_dim=350,
        hidden_dim=512,
        latent_dim=256,
        num_latent_tokens=8,
    )
    z = torch.randn(B, K, latent_dim)
    target_length = 80
    output = decoder(z, target_length)
    print(f"SPL Length-Aware Decoder: z {z.shape} → output {output.shape}")  # [2, 80, 350]
    
    print("\n✓ All tests passed!")
