#!/usr/bin/env python3
"""
SignLCM Training Script

Supports:
- VAE training (Phase 1)
- Sign Latent Diffusion training (Phase 2)  
- Sign LCM training (Phase 3)
- Text-to-Pose and Gloss-to-Pose modes
- Multiple text encoders: CLIP, mBART, Flan-T5, T5

Features:
- MPJPE-based best model selection
- Video visualization of predicted vs GT poses (SignMamba style)
- Comprehensive logging with loss + MPJPE metrics

Usage:
    # Train VAE
    python train.py --config configs/sign_vae.yaml --stage vae
    
    # Train SignLD (Text-to-Pose with Flan-T5)
    python train.py --config configs/sign_ld.yaml --stage sign_ld --input_mode text --text_encoder flan-t5
    
    # Train SignLD (Gloss-to-Pose with mBART)
    python train.py --config configs/sign_ld.yaml --stage sign_ld --input_mode gloss --text_encoder mbart
    
    # Train SignLCM
    python train.py --config configs/sign_lcm.yaml --stage sign_lcm
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from signlcm.utils import (
    load_config, save_config, set_seed, count_parameters,
    save_checkpoint, load_checkpoint, AverageMeter, EarlyStopping,
    compute_mpjpe, compute_pampjpe,
    plot_video, alter_DTW_timing, save_comparison_image,
)
from signlcm.data import create_dataloader, BoneTransform
from signlcm.models import (
    SignVAE, VAELoss, create_length_mask,
    create_text_encoder,
    create_sign_ld,
    create_sign_lcm,
)


def parse_args():
    parser = argparse.ArgumentParser(description='SignLCM Training')
    
    # Required arguments
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--stage', type=str, required=True, 
                       choices=['vae', 'sign_ld', 'sign_lcm'],
                       help='Training stage')
    
    # Input mode
    parser.add_argument('--input_mode', type=str, default=None,
                       choices=['text', 'gloss'],
                       help='Input mode: text (T2P) or gloss (G2P). Overrides config.')
    
    # Text encoder selection
    parser.add_argument('--text_encoder', type=str, default=None,
                       choices=['clip', 'mbart', 'flan-t5', 't5'],
                       help='Text encoder type. Overrides config.')
    
    # Model paths
    parser.add_argument('--vae_ckpt', type=str, default=None,
                       help='Path to pretrained VAE checkpoint')
    parser.add_argument('--teacher_ckpt', type=str, default=None,
                       help='Path to pretrained SignLD checkpoint (for LCM)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume training from checkpoint')
    
    # Training settings
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs. Overrides config.')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size. Overrides config.')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate. Overrides config.')
    
    # Visualization settings
    parser.add_argument('--save_video_every', type=int, default=10,
                       help='Save video every N epochs')
    parser.add_argument('--num_vis_samples', type=int, default=3,
                       help='Number of samples to visualize')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--exp_name', type=str, default=None,
                       help='Experiment name for logging')
    parser.add_argument('--debug', action='store_true',
                       help='Debug mode (small dataset)')
    
    return parser.parse_args()


def setup_experiment(config: Dict, args) -> Dict:
    """Setup experiment directory and logging."""
    
    # Create experiment name
    if args.exp_name:
        exp_name = args.exp_name
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        exp_name = f"{args.stage}_{config['DATA'].get('INPUT_MODE', 'text')}_{timestamp}"
    
    # Create directories
    exp_dir = Path(config['TRAINING']['SAVE_DIR']) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    (exp_dir / 'checkpoints').mkdir(exist_ok=True)
    (exp_dir / 'logs').mkdir(exist_ok=True)
    (exp_dir / 'videos').mkdir(exist_ok=True)
    (exp_dir / 'videos' / 'best').mkdir(exist_ok=True)
    
    # Save config
    save_config(config, str(exp_dir / 'config.yaml'))
    
    # Setup tensorboard
    writer = SummaryWriter(str(exp_dir / 'logs'))
    
    config['EXP_DIR'] = str(exp_dir)
    config['WRITER'] = writer
    
    print(f"\n{'='*60}")
    print(f"Experiment: {exp_name}")
    print(f"Directory: {exp_dir}")
    print(f"Stage: {args.stage}")
    print(f"Input Mode: {config['DATA'].get('INPUT_MODE', 'text')}")
    if 'TEXT_ENCODER' in config.get('MODEL', {}):
        print(f"Text Encoder: {config['MODEL']['TEXT_ENCODER']['TYPE']}")
    print(f"{'='*60}\n")
    
    return config


def apply_overrides(config: Dict, args) -> Dict:
    """Apply command line overrides to config."""
    
    # Input mode
    if args.input_mode:
        config['DATA']['INPUT_MODE'] = args.input_mode
        print(f"Override INPUT_MODE: {args.input_mode}")
    
    # Text encoder
    if args.text_encoder:
        if 'MODEL' not in config:
            config['MODEL'] = {}
        if 'TEXT_ENCODER' not in config['MODEL']:
            config['MODEL']['TEXT_ENCODER'] = {}
        config['MODEL']['TEXT_ENCODER']['TYPE'] = args.text_encoder
        print(f"Override TEXT_ENCODER: {args.text_encoder}")
    
    # Training settings
    if args.epochs:
        config['TRAINING']['EPOCHS'] = args.epochs
    if args.batch_size:
        config['TRAINING']['BATCH_SIZE'] = args.batch_size
    if args.lr:
        config['TRAINING']['LEARNING_RATE'] = args.lr
    
    # Hardware
    config['TRAINING']['DEVICE'] = args.device
    config['TRAINING']['NUM_WORKERS'] = args.num_workers
    
    # VAE checkpoint
    if args.vae_ckpt:
        if 'VAE' not in config.get('MODEL', {}):
            config['MODEL']['VAE'] = {}
        config['MODEL']['VAE']['CHECKPOINT'] = args.vae_ckpt
    
    # Teacher checkpoint (for LCM)
    if args.teacher_ckpt:
        if 'TEACHER' not in config.get('MODEL', {}):
            config['MODEL']['TEACHER'] = {}
        config['MODEL']['TEACHER']['CHECKPOINT'] = args.teacher_ckpt
    
    return config


# ============================================================
# Visualization Functions
# ============================================================

@torch.no_grad()
def save_videos(
    config: Dict,
    model,
    dataloader,
    epoch: int,
    stage: str,
    device: torch.device,
    num_samples: int = 3,
    is_best: bool = False,
    bone_transform: Optional[BoneTransform] = None,
):
    """
    Save visualization videos comparing predicted and GT poses.
    
    Args:
        config: Training config
        model: Trained model (VAE, SignLD, or SignLCM)
        dataloader: Validation dataloader
        epoch: Current epoch number
        stage: Training stage ('vae', 'sign_ld', 'sign_lcm')
        device: Torch device
        num_samples: Number of samples to save
        is_best: If True, save to 'best' folder
        bone_transform: BoneTransform for converting 4D bones back to 3D joints
    """
    model.eval()
    
    # Determine save directory
    exp_dir = config['EXP_DIR']
    if is_best:
        save_dir = os.path.join(exp_dir, 'videos', 'best')
    else:
        save_dir = os.path.join(exp_dir, 'videos', f'epoch_{epoch}')
    os.makedirs(save_dir, exist_ok=True)
    
    input_mode = config['DATA'].get('INPUT_MODE', 'text')
    use_7d = config['DATA'].get('USE_7D', True)
    
    try:
        batch = next(iter(dataloader))
    except StopIteration:
        print("Could not get a batch from dataloader.")
        return 0.0
    
    # Move data to device
    trg = batch['trg'].to(device)
    mask = batch.get('trg_mask')
    if mask is not None:
        mask = mask.to(device)
    
    # Get text/gloss input
    if input_mode == 'gloss':
        texts = batch.get('gloss', batch.get('text', ['']*len(trg)))
    else:
        texts = batch.get('text', ['']*len(trg))
    
    B, T, D = trg.shape
    num_samples = min(num_samples, B)
    
    print(f"\nSaving {num_samples} visualization videos for epoch {epoch}...")
    
    # Generate predictions based on stage
    try:
        if stage == 'vae':
            # VAE: encode and decode
            outputs = model(trg, mask)
            pred = outputs['recon']
        elif stage in ['sign_ld', 'sign_lcm']:
            # Diffusion/LCM: generate from text
            if hasattr(model, 'generate'):
                pred = model.generate(
                    texts=texts[:num_samples],
                    seq_len=T,
                    num_steps=4 if stage == 'sign_lcm' else 50,
                )
            elif hasattr(model, 'sample'):
                pred = model.sample(
                    texts=texts[:num_samples],
                    seq_len=T,
                )
            else:
                # Fallback: use forward pass
                outputs = model(pose=trg, texts=texts, mask=mask)
                pred = outputs.get('pred', outputs.get('recon', trg))
        else:
            pred = trg
    except Exception as e:
        print(f"Warning: Could not generate predictions: {e}")
        pred = trg
    
    # Convert to numpy
    pred_np = pred[:num_samples].detach().cpu()
    gt_np = trg[:num_samples].detach().cpu()
    
    # If using 4D bone, convert back to 3D joints for visualization
    if use_7d and bone_transform is not None:
        try:
            pred_np = bone_transform.bones_to_joints(pred_np)
            gt_np = bone_transform.bones_to_joints(gt_np)
        except Exception as e:
            print(f"Warning: Could not convert 4D bones to joints: {e}")
    
    # Save each sample
    mpjpe_scores = []
    for i in range(num_samples):
        pred_i = pred_np[i].numpy()  # [T, D]
        gt_i = gt_np[i].numpy()  # [T, D]
        
        # Get valid length from mask
        if mask is not None:
            try:
                valid_len = int(mask[i].sum().item())
                if valid_len > 0:
                    pred_i = pred_i[:valid_len]
                    gt_i = gt_i[:valid_len]
            except:
                pass
        
        # Apply DTW alignment
        aligned_pred, gt_aligned, dtw_score = alter_DTW_timing(pred_i, gt_i)
        
        # Compute MPJPE for this sample
        pose_dim = min(150, pred_i.shape[-1])
        num_joints = pose_dim // 3
        try:
            mpjpe_i = np.mean(np.sqrt(np.sum(
                (aligned_pred[:, :pose_dim] - gt_aligned[:, :pose_dim]).reshape(-1, num_joints, 3) ** 2, 
                axis=-1
            )))
        except:
            mpjpe_i = 0.0
        mpjpe_scores.append(mpjpe_i)
        
        # Get text for filename
        text_str = texts[i] if isinstance(texts[i], str) else str(texts[i])
        text_str = text_str.replace('</s>', '').replace('<pad>', '').strip()
        filename_safe = text_str[:30].replace(' ', '_').replace('/', '_').replace('\\', '_')
        if not filename_safe:
            filename_safe = f"sample_{i}"
        
        # Save video
        video_name = f"{i:02d}_{filename_safe}_mpjpe{mpjpe_i:.4f}.mp4"
        
        try:
            plot_video(
                joints=aligned_pred,
                file_path=save_dir,
                video_name=video_name,
                references=gt_aligned,
                skip_frames=1,
                sequence_ID=f"Sample {i}: {text_str[:50]}...\nMPJPE: {mpjpe_i:.4f}, DTW: {dtw_score:.2f}",
                fps=25
            )
        except Exception as e:
            print(f"Warning: Could not save video {i}: {e}")
        
        # Also save a static image of the middle frame
        try:
            mid_frame = len(aligned_pred) // 2
            save_comparison_image(
                pred_pose=aligned_pred,
                gt_pose=gt_aligned,
                save_path=os.path.join(save_dir, f"{i:02d}_{filename_safe}_frame{mid_frame}.png"),
                frame_idx=mid_frame,
                title=f"Sample {i}: {text_str[:40]}... | MPJPE: {mpjpe_i:.4f}"
            )
        except Exception as e:
            print(f"Warning: Could not save image {i}: {e}")
    
    avg_mpjpe = np.mean(mpjpe_scores) if mpjpe_scores else 0.0
    print(f"Visualization complete. Avg MPJPE: {avg_mpjpe:.4f}")
    print(f"Videos saved to: {save_dir}")
    
    return avg_mpjpe


# ============================================================
# VAE Training
# ============================================================

def train_vae(config: Dict, args):
    """Train Sign VAE."""
    device = torch.device(config['TRAINING']['DEVICE'])
    
    # Create dataloader
    train_loader = create_dataloader(config, split='train')
    val_loader = create_dataloader(config, split='dev')
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    model = SignVAE(config).to(device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Loss function
    use_7d = config['DATA'].get('USE_7D', True)
    loss_fn = VAELoss(config, use_7d=use_7d)
    
    # Bone transform for visualization
    bone_transform = BoneTransform() if use_7d else None
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['TRAINING']['LEARNING_RATE'],
        weight_decay=config['TRAINING']['WEIGHT_DECAY'],
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['TRAINING']['EPOCHS'],
    )
    
    # Resume if specified
    start_epoch = 0
    best_mpjpe = float('inf')
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch = ckpt['epoch'] + 1
        best_mpjpe = ckpt.get('best_mpjpe', float('inf'))
    
    # Training loop
    writer = config.get('WRITER')
    best_val_loss = float('inf')
    early_stopping = EarlyStopping(patience=50, mode='min')
    
    for epoch in range(start_epoch, config['TRAINING']['EPOCHS']):
        # ========================
        # Train
        # ========================
        model.train()
        train_loss = AverageMeter()
        train_mpjpe = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["TRAINING"]["EPOCHS"]} [Train]')
        for batch in pbar:
            # Move to device
            trg = batch['trg'].to(device)
            lengths = batch['lengths'].to(device)
            mask = batch.get('trg_mask')
            if mask is not None:
                mask = mask.to(device)
            
            # Forward with lengths (decoder uses max(lengths) as target length)
            outputs = model(trg, mask, lengths=lengths)
            
            # Compute loss with lengths for proper masking
            loss, loss_dict = loss_fn(outputs, trg, mask, lengths=lengths)
            
            # Compute MPJPE (only on valid frames)
            pred = outputs['recon']
            mpjpe = compute_mpjpe(pred, trg, mask)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss.update(loss.item(), trg.shape[0])
            train_mpjpe.update(mpjpe.item(), trg.shape[0])
            pbar.set_postfix({
                'loss': f"{train_loss.avg:.4f}",
                'mpjpe': f"{train_mpjpe.avg:.4f}"
            })
        
        scheduler.step()
        
        # ========================
        # Validation
        # ========================
        model.eval()
        val_loss = AverageMeter()
        val_mpjpe = AverageMeter()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]'):
                trg = batch['trg'].to(device)
                lengths = batch['lengths'].to(device)
                mask = batch.get('trg_mask')
                if mask is not None:
                    mask = mask.to(device)
                
                outputs = model(trg, mask, lengths=lengths)
                loss, _ = loss_fn(outputs, trg, mask, lengths=lengths)
                
                pred = outputs['recon']
                mpjpe = compute_mpjpe(pred, trg, mask)
                
                val_loss.update(loss.item(), trg.shape[0])
                val_mpjpe.update(mpjpe.item(), trg.shape[0])
        
        # ========================
        # Logging
        # ========================
        if writer:
            writer.add_scalar('train/loss', train_loss.avg, epoch)
            writer.add_scalar('train/mpjpe', train_mpjpe.avg, epoch)
            writer.add_scalar('val/loss', val_loss.avg, epoch)
            writer.add_scalar('val/mpjpe', val_mpjpe.avg, epoch)
            writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train - Loss: {train_loss.avg:.4f}, MPJPE: {train_mpjpe.avg:.4f}")
        print(f"  Val   - Loss: {val_loss.avg:.4f}, MPJPE: {val_mpjpe.avg:.4f}")
        
        # ========================
        # Save best model (MPJPE-based)
        # ========================
        is_best = val_mpjpe.avg < best_mpjpe
        if is_best:
            best_mpjpe = val_mpjpe.avg
            print(f"  ★ New best MPJPE: {best_mpjpe:.4f}")
            
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', 'best.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            # Save visualization for best model
            save_videos(
                config, model, val_loader, epoch, 'vae', device,
                num_samples=args.num_vis_samples,
                is_best=True,
                bone_transform=bone_transform
            )
        
        # ========================
        # Periodic saves
        # ========================
        if (epoch + 1) % args.save_video_every == 0:
            # Save periodic checkpoint
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', f'epoch_{epoch+1}.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            # Save videos
            save_videos(
                config, model, val_loader, epoch, 'vae', device,
                num_samples=args.num_vis_samples,
                is_best=False,
                bone_transform=bone_transform
            )
        
        # Early stopping check
        if early_stopping(val_mpjpe.avg):
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best MPJPE: {best_mpjpe:.4f}")
    print(f"{'='*60}")


# ============================================================
# Sign Latent Diffusion Training
# ============================================================

def train_sign_ld(config: Dict, args):
    """Train Sign Latent Diffusion model."""
    device = torch.device(config['TRAINING']['DEVICE'])
    
    # Create dataloader
    train_loader = create_dataloader(config, split='train')
    val_loader = create_dataloader(config, split='dev')
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Load pretrained VAE
    vae = SignVAE(config).to(device)
    vae_ckpt = config['MODEL']['VAE'].get('CHECKPOINT')
    if vae_ckpt and os.path.exists(vae_ckpt):
        load_checkpoint(vae_ckpt, vae, device=device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    # Create text encoder
    text_encoder = create_text_encoder(config).to(device)
    
    # Create model
    model = create_sign_ld(config, vae, text_encoder).to(device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Bone transform
    use_7d = config['DATA'].get('USE_7D', True)
    bone_transform = BoneTransform() if use_7d else None
    
    # Optimizer
    optimizer = optim.AdamW(
        model.denoiser.parameters(),
        lr=config['TRAINING']['LEARNING_RATE'],
        weight_decay=config['TRAINING']['WEIGHT_DECAY'],
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['TRAINING']['EPOCHS'],
    )
    
    # Resume
    start_epoch = 0
    best_mpjpe = float('inf')
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch = ckpt['epoch'] + 1
        best_mpjpe = ckpt.get('best_mpjpe', float('inf'))
    
    # Training loop
    writer = config.get('WRITER')
    best_val_loss = float('inf')
    input_mode = config['DATA'].get('INPUT_MODE', 'text')
    
    for epoch in range(start_epoch, config['TRAINING']['EPOCHS']):
        # ========================
        # Train
        # ========================
        model.train()
        train_loss = AverageMeter()
        train_mpjpe = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["TRAINING"]["EPOCHS"]} [Train]')
        for batch in pbar:
            trg = batch['trg'].to(device)
            mask = batch.get('trg_mask')
            if mask is not None:
                mask = mask.to(device)
            
            if input_mode == 'gloss':
                texts = batch.get('gloss', batch.get('text'))
            else:
                texts = batch.get('text')
            
            # Forward
            outputs = model(pose=trg, texts=texts, mask=mask)
            loss = outputs['loss']
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(), 1.0)
            optimizer.step()
            
            train_loss.update(loss.item(), trg.shape[0])
            pbar.set_postfix({'loss': f"{train_loss.avg:.4f}"})
        
        scheduler.step()
        
        # ========================
        # Validation with MPJPE
        # ========================
        model.eval()
        val_loss = AverageMeter()
        val_mpjpe = AverageMeter()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]')):
                trg = batch['trg'].to(device)
                mask = batch.get('trg_mask')
                if mask is not None:
                    mask = mask.to(device)
                
                if input_mode == 'gloss':
                    texts = batch.get('gloss', batch.get('text'))
                else:
                    texts = batch.get('text')
                
                # Compute loss
                outputs = model(pose=trg, texts=texts, mask=mask)
                val_loss.update(outputs['loss'].item(), trg.shape[0])
                
                # Compute MPJPE every few batches (expensive)
                if batch_idx % 10 == 0:
                    # Generate samples
                    try:
                        if hasattr(model, 'generate'):
                            pred = model.generate(
                                texts=texts,
                                seq_len=trg.shape[1],
                                num_steps=20,  # Reduced for speed
                            )
                        else:
                            pred = outputs.get('pred', trg)
                        
                        mask_2d = mask.squeeze(-1) if mask is not None and mask.dim() > 2 else mask
                        mpjpe = compute_mpjpe(pred, trg, mask_2d)
                        val_mpjpe.update(mpjpe.item(), trg.shape[0])
                    except Exception as e:
                        pass
        
        # ========================
        # Logging
        # ========================
        if writer:
            writer.add_scalar('train/loss', train_loss.avg, epoch)
            writer.add_scalar('val/loss', val_loss.avg, epoch)
            if val_mpjpe.count > 0:
                writer.add_scalar('val/mpjpe', val_mpjpe.avg, epoch)
            writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)
        
        mpjpe_str = f"{val_mpjpe.avg:.4f}" if val_mpjpe.count > 0 else "N/A"
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train - Loss: {train_loss.avg:.4f}")
        print(f"  Val   - Loss: {val_loss.avg:.4f}, MPJPE: {mpjpe_str}")
        
        # ========================
        # Save best model (MPJPE-based)
        # ========================
        current_mpjpe = val_mpjpe.avg if val_mpjpe.count > 0 else float('inf')
        is_best = current_mpjpe < best_mpjpe
        
        if is_best:
            best_mpjpe = current_mpjpe
            print(f"  ★ New best MPJPE: {best_mpjpe:.4f}")
            
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', 'best.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            # Save visualization for best model
            save_videos(
                config, model, val_loader, epoch, 'sign_ld', device,
                num_samples=args.num_vis_samples,
                is_best=True,
                bone_transform=bone_transform
            )
        
        # ========================
        # Periodic saves
        # ========================
        if (epoch + 1) % args.save_video_every == 0:
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', f'epoch_{epoch+1}.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            save_videos(
                config, model, val_loader, epoch, 'sign_ld', device,
                num_samples=args.num_vis_samples,
                is_best=False,
                bone_transform=bone_transform
            )
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best MPJPE: {best_mpjpe:.4f}")
    print(f"{'='*60}")


# ============================================================
# Sign LCM Training
# ============================================================

def train_sign_lcm(config: Dict, args):
    """Train Sign Latent Consistency Model."""
    device = torch.device(config['TRAINING']['DEVICE'])
    
    # Create dataloader
    train_loader = create_dataloader(config, split='train')
    val_loader = create_dataloader(config, split='dev')
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Load pretrained VAE
    vae = SignVAE(config).to(device)
    vae_ckpt = config['MODEL']['VAE'].get('CHECKPOINT')
    if vae_ckpt and os.path.exists(vae_ckpt):
        load_checkpoint(vae_ckpt, vae, device=device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    # Create text encoder
    text_encoder = create_text_encoder(config).to(device)
    
    # Load teacher model (pretrained SignLD)
    teacher = None
    teacher_ckpt = config['MODEL'].get('TEACHER', {}).get('CHECKPOINT')
    if teacher_ckpt and os.path.exists(teacher_ckpt):
        teacher = create_sign_ld(config, vae, text_encoder).to(device)
        load_checkpoint(teacher_ckpt, teacher, device=device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False
        print(f"Teacher model loaded from: {teacher_ckpt}")
    
    # Create LCM model
    model = create_sign_lcm(config, vae, text_encoder, teacher).to(device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Bone transform
    use_7d = config['DATA'].get('USE_7D', True)
    bone_transform = BoneTransform() if use_7d else None
    
    # Optimizer
    optimizer = optim.AdamW(
        model.denoiser.parameters(),
        lr=config['TRAINING']['LEARNING_RATE'],
        weight_decay=config['TRAINING']['WEIGHT_DECAY'],
    )
    
    # Resume
    start_epoch = 0
    best_mpjpe = float('inf')
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch = ckpt['epoch'] + 1
        best_mpjpe = ckpt.get('best_mpjpe', float('inf'))
    
    # Training loop
    writer = config.get('WRITER')
    best_val_loss = float('inf')
    input_mode = config['DATA'].get('INPUT_MODE', 'text')
    
    for epoch in range(start_epoch, config['TRAINING']['EPOCHS']):
        # ========================
        # Train
        # ========================
        model.train()
        train_loss = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["TRAINING"]["EPOCHS"]} [Train]')
        for batch_idx, batch in enumerate(pbar):
            trg = batch['trg'].to(device)
            mask = batch.get('trg_mask')
            if mask is not None:
                mask = mask.to(device)
            
            if input_mode == 'gloss':
                texts = batch.get('gloss', batch.get('text'))
            else:
                texts = batch.get('text')
            
            # Forward
            outputs = model(pose=trg, texts=texts, mask=mask)
            loss = outputs['loss']
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(), 1.0)
            optimizer.step()
            
            # Update EMA
            model.update_ema()
            
            train_loss.update(loss.item(), trg.shape[0])
            pbar.set_postfix({'loss': f"{train_loss.avg:.4f}"})
        
        # ========================
        # Validation with MPJPE
        # ========================
        model.eval()
        val_loss = AverageMeter()
        val_mpjpe = AverageMeter()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]')):
                trg = batch['trg'].to(device)
                mask = batch.get('trg_mask')
                if mask is not None:
                    mask = mask.to(device)
                
                if input_mode == 'gloss':
                    texts = batch.get('gloss', batch.get('text'))
                else:
                    texts = batch.get('text')
                
                # Compute loss
                outputs = model(pose=trg, texts=texts, mask=mask)
                val_loss.update(outputs['loss'].item(), trg.shape[0])
                
                # Compute MPJPE with LCM inference (fast!)
                if batch_idx % 5 == 0:
                    try:
                        # LCM is fast, can afford to sample more often
                        if hasattr(model, 'generate'):
                            pred = model.generate(
                                texts=texts,
                                seq_len=trg.shape[1],
                                num_steps=4,  # LCM uses 1-4 steps
                            )
                        else:
                            pred = outputs.get('pred', trg)
                        
                        mask_2d = mask.squeeze(-1) if mask is not None and mask.dim() > 2 else mask
                        mpjpe = compute_mpjpe(pred, trg, mask_2d)
                        val_mpjpe.update(mpjpe.item(), trg.shape[0])
                    except Exception as e:
                        pass
        
        # ========================
        # Logging
        # ========================
        if writer:
            writer.add_scalar('train/loss', train_loss.avg, epoch)
            writer.add_scalar('val/loss', val_loss.avg, epoch)
            if val_mpjpe.count > 0:
                writer.add_scalar('val/mpjpe', val_mpjpe.avg, epoch)
        
        mpjpe_str = f"{val_mpjpe.avg:.4f}" if val_mpjpe.count > 0 else "N/A"
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train - Loss: {train_loss.avg:.4f}")
        print(f"  Val   - Loss: {val_loss.avg:.4f}, MPJPE: {mpjpe_str}")
        
        # ========================
        # Save best model (MPJPE-based)
        # ========================
        current_mpjpe = val_mpjpe.avg if val_mpjpe.count > 0 else float('inf')
        is_best = current_mpjpe < best_mpjpe
        
        if is_best:
            best_mpjpe = current_mpjpe
            print(f"  ★ New best MPJPE: {best_mpjpe:.4f}")
            
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', 'best.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            # Save visualization for best model
            save_videos(
                config, model, val_loader, epoch, 'sign_lcm', device,
                num_samples=args.num_vis_samples,
                is_best=True,
                bone_transform=bone_transform
            )
        
        # ========================
        # Periodic saves
        # ========================
        if (epoch + 1) % args.save_video_every == 0:
            save_checkpoint(
                model, optimizer, epoch, 0, val_loss.avg,
                os.path.join(config['EXP_DIR'], 'checkpoints', f'epoch_{epoch+1}.ckpt'),
                config=config,
                best_mpjpe=best_mpjpe
            )
            
            save_videos(
                config, model, val_loader, epoch, 'sign_lcm', device,
                num_samples=args.num_vis_samples,
                is_best=False,
                bone_transform=bone_transform
            )
            
            # Benchmark speed
            try:
                print("\nSpeed benchmark:")
                speed_results = model.benchmark_speed(
                    seq_len=100,
                    num_runs=50,
                    device=device
                )
                print(f"  Mean: {speed_results['mean_ms']:.2f}ms")
                print(f"  FPS: {speed_results['fps']:.1f}")
            except:
                pass
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best MPJPE: {best_mpjpe:.4f}")
    print(f"{'='*60}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load config
    config = load_config(args.config)
    
    # Apply overrides
    config = apply_overrides(config, args)
    
    # Setup experiment
    config = setup_experiment(config, args)
    
    # Train
    if args.stage == 'vae':
        train_vae(config, args)
    elif args.stage == 'sign_ld':
        train_sign_ld(config, args)
    elif args.stage == 'sign_lcm':
        train_sign_lcm(config, args)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")
    
    # Cleanup
    if config.get('WRITER'):
        config['WRITER'].close()


if __name__ == '__main__':
    main()
