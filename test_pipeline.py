#!/usr/bin/env python3
"""
SignLCM Full Pipeline Test

Tests:
1. BoneTransform (ID conversion: 150 <-> 350)
2. SignVAE model
3. Dataset with dummy data
4. Full forward pass
"""

import os
import sys
import tempfile
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def create_dummy_data(data_dir: str, num_samples: int = 10):
    """Create dummy data files for testing."""
    os.makedirs(data_dir, exist_ok=True)
    
    # Create dummy files
    txt_lines = []
    skels_lines = []
    gloss_lines = []
    files_lines = []
    
    for i in range(num_samples):
        # Text: simple sentence
        txt_lines.append(f"this is sample sentence number {i}")
        
        # Gloss
        gloss_lines.append(f"SAMPLE SENTENCE {i}")
        
        # Skeleton: random frames (T frames × 151 values per frame)
        # 151 = 150 (joints) + 1 (counter)
        num_frames = 50 + i * 5  # Variable length
        frame_values = []
        for f in range(num_frames):
            # 150 joint values + 1 counter
            joints = [f"{v:.6f}" for v in torch.randn(150).tolist()]
            counter = f"{f / num_frames:.6f}"  # Normalized counter
            frame_values.extend(joints + [counter])
        skels_lines.append(" ".join(frame_values))
        
        # File ID
        files_lines.append(f"sample_{i:04d}")
    
    # Write files
    with open(os.path.join(data_dir, "train.txt"), "w") as f:
        f.write("\n".join(txt_lines))
    with open(os.path.join(data_dir, "train.skels"), "w") as f:
        f.write("\n".join(skels_lines))
    with open(os.path.join(data_dir, "train.gloss"), "w") as f:
        f.write("\n".join(gloss_lines))
    with open(os.path.join(data_dir, "train.files"), "w") as f:
        f.write("\n".join(files_lines))
    
    # Create dev/test (same format, fewer samples)
    for split in ["dev", "test"]:
        with open(os.path.join(data_dir, f"{split}.txt"), "w") as f:
            f.write("\n".join(txt_lines[:3]))
        with open(os.path.join(data_dir, f"{split}.skels"), "w") as f:
            f.write("\n".join(skels_lines[:3]))
        with open(os.path.join(data_dir, f"{split}.gloss"), "w") as f:
            f.write("\n".join(gloss_lines[:3]))
        with open(os.path.join(data_dir, f"{split}.files"), "w") as f:
            f.write("\n".join(files_lines[:3]))
    
    print(f"Created dummy data in {data_dir}")
    return data_dir


def test_bone_transform():
    """Test bone transform module."""
    print("\n" + "=" * 60)
    print("TEST 1: BoneTransform")
    print("=" * 60)
    
    from signlcm.data.bone_transform import (
        BoneTransform, ID, ID_inverse, BoneLoss, PHOENIX_SKELETON,
        split_body_hands_7d, split_body_hands_3d
    )
    
    B, T = 2, 20
    joints_3d = torch.randn(B, T, 150)
    
    # Test ID
    joints_7d = ID(joints_3d)
    print(f"  ID: {joints_3d.shape} -> {joints_7d.shape}")
    assert joints_7d.shape == (B, T, 350)
    
    # Test ID_inverse
    recon = ID_inverse(joints_7d)
    print(f"  ID_inverse: {joints_7d.shape} -> {recon.shape}")
    assert recon.shape == (B, T, 150)
    
    error = (joints_3d - recon).abs().mean()
    print(f"  Reconstruction error: {error:.8f}")
    assert error < 1e-6
    
    # Test BoneTransform class
    transform = BoneTransform(num_joints=50)
    out = transform(joints_3d)
    assert out.shape == (B, T, 350)
    print(f"  BoneTransform class: OK")
    
    # Test split
    body, rhand, lhand = split_body_hands_7d(joints_7d)
    assert body.shape == (B, T, 56)
    assert rhand.shape == (B, T, 147)
    assert lhand.shape == (B, T, 147)
    print(f"  Body/Hand split (7D): {body.shape}, {rhand.shape}, {lhand.shape}")
    
    # Test BoneLoss
    loss_fn = BoneLoss()
    pred = joints_7d + torch.randn_like(joints_7d) * 0.1
    loss, loss_dict = loss_fn(pred, joints_7d)
    print(f"  BoneLoss: {loss.item():.4f}")
    
    # Test skeleton
    assert len(PHOENIX_SKELETON) == 50
    print(f"  PHOENIX_SKELETON: {len(PHOENIX_SKELETON)} entries")
    
    print("  ✓ All BoneTransform tests passed!")
    return True


def test_sign_vae():
    """Test SignVAE model."""
    print("\n" + "=" * 60)
    print("TEST 2: SignVAE Model")
    print("=" * 60)
    
    from signlcm.models.vae.sign_vae import SignVAE, VAELoss
    
    config = {
        'DATA': {
            'NUM_JOINTS': 50,
            'USE_7D': True,
        },
        'MODEL': {
            'VAE': {
                'LATENT_DIM': 256,
                'HIDDEN_DIM': 512,
                'NUM_LAYERS': 2,  # Reduced for testing
                'NUM_HEADS': 8,
                'DROPOUT': 0.1,
                'ENCODER': {
                    'USE_BODY_HAND_SPLIT': True,
                },
            },
        },
        'TRAINING': {
            'LOSS': {
                'RECON_WEIGHT': 1.0,
                'KL_WEIGHT': 1e-4,
                'POSITION_WEIGHT': 1.0,
                'BONE_DIRECTION_WEIGHT': 1.0,
                'VELOCITY_WEIGHT': 0.1,
            },
        },
    }
    
    model = SignVAE(config)
    print(f"  Model created: input_dim={model.input_dim}, latent_dim={model.latent_dim}")
    
    B, T = 2, 50
    x = torch.randn(B, T, 350)  # 7D format
    mask = torch.ones(B, T)
    
    # Forward pass
    outputs = model(x, mask)
    print(f"  Forward: input {x.shape} -> recon {outputs['recon'].shape}, latent {outputs['z'].shape}")
    assert outputs['recon'].shape == (B, T, 350)
    
    # Loss
    loss_fn = VAELoss(config, use_7d=True)
    loss, loss_dict = loss_fn(outputs, x, mask)
    print(f"  Loss: {loss.item():.4f}")
    
    # Test without split encoding
    config['MODEL']['VAE']['ENCODER']['USE_BODY_HAND_SPLIT'] = False
    model_no_split = SignVAE(config)
    outputs2 = model_no_split(x, mask)
    assert outputs2['recon'].shape == (B, T, 350)
    print(f"  Model without split: OK")
    
    print("  ✓ All SignVAE tests passed!")
    return True


def test_dataset():
    """Test dataset with dummy data."""
    print("\n" + "=" * 60)
    print("TEST 3: Dataset")
    print("=" * 60)
    
    from signlcm.data.dataset import SignLCMDataset, create_dataloader, collate_fn
    
    # Create temp directory with dummy data
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = create_dummy_data(tmpdir)
        
        # Create dataset
        dataset = SignLCMDataset(
            data_path=os.path.join(data_dir, "train"),
            src_ext='txt',
            trg_ext='skels',
            gloss_ext='gloss',
            files_ext='files',
            input_mode='text',
            trg_size=150,
            num_joints=50,
            skip_frames=1,
            max_seq_length=300,
            use_4d_bone=True,  # This triggers 7D conversion
            use_counter=True,
            split='train',
        )
        
        print(f"  Dataset size: {len(dataset)}")
        assert len(dataset) > 0
        
        # Get item
        sample = dataset[0]
        print(f"  Sample keys: {list(sample.keys())}")
        print(f"  src shape: {sample['src'].shape}")
        print(f"  trg shape: {sample['trg'].shape}")  # Should be [T, 350]
        print(f"  trg_3d shape: {sample['trg_3d'].shape}")  # Should be [T, 150]
        
        assert sample['trg'].shape[-1] == 350, f"Expected 350D, got {sample['trg'].shape[-1]}"
        assert sample['trg_3d'].shape[-1] == 150
        
        # Test dataloader
        config = {
            'DATA': {
                'TRAIN_PATH': os.path.join(data_dir, 'train'),
                'DEV_PATH': os.path.join(data_dir, 'dev'),
                'TEST_PATH': os.path.join(data_dir, 'test'),
                'SRC_LANG': 'txt',
                'TRG_LANG': 'skels',
                'GLOSS_LANG': 'gloss',
                'FILES_LANG': 'files',
                'INPUT_MODE': 'text',
                'TRG_SIZE': 150,
                'NUM_JOINTS': 50,
                'SKIP_FRAMES': 1,
                'MAX_SENT_LENGTH': 300,
                'USE_4D_BONE': True,
                'USE_COUNTER': True,
            },
            'TRAINING': {
                'BATCH_SIZE': 2,
                'NUM_WORKERS': 0,
            },
        }
        
        loader = create_dataloader(config, split='train')
        batch = next(iter(loader))
        print(f"  Batch trg shape: {batch['trg'].shape}")  # [B, T, 350]
        
        assert batch['trg'].shape[-1] == 350
        
    print("  ✓ All Dataset tests passed!")
    return True


def test_full_pipeline():
    """Test full training pipeline."""
    print("\n" + "=" * 60)
    print("TEST 4: Full Pipeline")
    print("=" * 60)
    
    from signlcm.data.bone_transform import BoneTransform, ID, ID_inverse
    from signlcm.models.vae.sign_vae import SignVAE, VAELoss
    
    # Config
    config = {
        'DATA': {
            'NUM_JOINTS': 50,
            'USE_7D': True,
        },
        'MODEL': {
            'VAE': {
                'LATENT_DIM': 128,
                'HIDDEN_DIM': 256,
                'NUM_LAYERS': 2,
                'NUM_HEADS': 4,
                'DROPOUT': 0.1,
                'ENCODER': {
                    'USE_BODY_HAND_SPLIT': False,
                },
            },
        },
        'TRAINING': {
            'LOSS': {
                'RECON_WEIGHT': 1.0,
                'KL_WEIGHT': 1e-4,
                'POSITION_WEIGHT': 1.0,
                'BONE_DIRECTION_WEIGHT': 1.0,
                'VELOCITY_WEIGHT': 0.1,
            },
        },
    }
    
    # Create model
    model = SignVAE(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = VAELoss(config, use_7d=True)
    
    # Dummy data (simulating dataset output)
    B, T = 4, 30
    joints_3d = torch.randn(B, T, 150)  # Original 3D
    joints_7d = ID(joints_3d)  # Convert to 7D
    mask = torch.ones(B, T)
    
    print(f"  Input (3D): {joints_3d.shape}")
    print(f"  Input (7D): {joints_7d.shape}")
    
    # Training step
    model.train()
    for step in range(3):
        optimizer.zero_grad()
        
        outputs = model(joints_7d, mask)
        loss, loss_dict = loss_fn(outputs, joints_7d, mask)
        
        loss.backward()
        optimizer.step()
        
        print(f"  Step {step+1}: loss={loss.item():.4f}")
    
    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(joints_7d, mask)
        recon_7d = outputs['recon']
        
        # Convert back to 3D for evaluation
        recon_3d = ID_inverse(recon_7d)
        
        print(f"  Reconstruction (7D): {recon_7d.shape}")
        print(f"  Reconstruction (3D): {recon_3d.shape}")
        
        # MPJPE (in 3D space)
        mpjpe = (recon_3d - joints_3d).norm(dim=-1).mean()
        print(f"  MPJPE: {mpjpe:.4f}")
    
    print("  ✓ Full pipeline test passed!")
    return True


def main():
    print("=" * 60)
    print("SignLCM Full Pipeline Test")
    print("=" * 60)
    
    all_passed = True
    
    try:
        all_passed &= test_bone_transform()
    except Exception as e:
        print(f"  ✗ BoneTransform test failed: {e}")
        all_passed = False
    
    try:
        all_passed &= test_sign_vae()
    except Exception as e:
        print(f"  ✗ SignVAE test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        all_passed &= test_dataset()
    except Exception as e:
        print(f"  ✗ Dataset test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        all_passed &= test_full_pipeline()
    except Exception as e:
        print(f"  ✗ Full pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED! ✓")
    else:
        print("SOME TESTS FAILED! ✗")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
