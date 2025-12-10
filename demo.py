#!/usr/bin/env python3
"""
SignLCM Demo & Inference Script

Generate sign language poses from text or gloss input.

Usage:
    # Generate from text (with Flan-T5 encoder)
    python demo.py --model_path checkpoints/sign_lcm/best.ckpt \
                   --input "Hello, how are you?" \
                   --input_mode text \
                   --output output.mp4
    
    # Generate from gloss (with mBART encoder)
    python demo.py --model_path checkpoints/sign_lcm/best.ckpt \
                   --input "HELLO HOW YOU" \
                   --input_mode gloss \
                   --output output.mp4
    
    # Interactive mode
    python demo.py --model_path checkpoints/sign_lcm/best.ckpt --interactive
    
    # Benchmark speed
    python demo.py --model_path checkpoints/sign_lcm/best.ckpt --benchmark
"""

import os
import sys
import argparse
from pathlib import Path
import time

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from signlcm.utils import load_config, load_checkpoint, create_pose_animation
from signlcm.models import SignVAE, create_text_encoder, create_sign_lcm


def parse_args():
    parser = argparse.ArgumentParser(description='SignLCM Demo')
    
    # Model
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained SignLCM checkpoint')
    parser.add_argument('--config', type=str, default=None,
                       help='Config file (default: load from checkpoint)')
    
    # Input
    parser.add_argument('--input', type=str, default=None,
                       help='Input text or gloss')
    parser.add_argument('--input_file', type=str, default=None,
                       help='File with input texts (one per line)')
    parser.add_argument('--input_mode', type=str, default='text',
                       choices=['text', 'gloss'],
                       help='Input mode')
    
    # Generation settings
    parser.add_argument('--seq_len', type=int, default=100,
                       help='Output sequence length (frames)')
    parser.add_argument('--num_steps', type=int, default=1,
                       help='Number of LCM inference steps (1-4)')
    parser.add_argument('--cfg_scale', type=float, default=7.5,
                       help='Classifier-free guidance scale')
    
    # Output
    parser.add_argument('--output', type=str, default='output.gif',
                       help='Output file path (gif/mp4/npy)')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for batch processing')
    
    # Modes
    parser.add_argument('--interactive', action='store_true',
                       help='Interactive mode')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run speed benchmark')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    
    return parser.parse_args()


def load_model(args):
    """Load trained SignLCM model."""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    config = checkpoint.get('config')
    
    if args.config:
        config = load_config(args.config)
    
    if config is None:
        raise ValueError("Config not found. Please provide --config argument.")
    
    # Override input mode
    config['DATA']['INPUT_MODE'] = args.input_mode
    
    print(f"\nLoading model...")
    print(f"  Input mode: {args.input_mode}")
    print(f"  Text encoder: {config['MODEL']['TEXT_ENCODER']['TYPE']}")
    
    # Create VAE
    vae = SignVAE(config).to(device)
    vae.eval()
    
    # Create text encoder
    text_encoder = create_text_encoder(config).to(device)
    
    # Create LCM
    model = create_sign_lcm(config, vae, text_encoder).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"  Model loaded successfully!")
    
    return model, config, device


def generate_pose(model, text: str, args, device):
    """Generate pose from text/gloss input."""
    
    with torch.no_grad():
        start_time = time.time()
        
        poses = model.sample(
            texts=[text],
            seq_len=args.seq_len,
            num_inference_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            device=device,
        )
        
        inference_time = (time.time() - start_time) * 1000
    
    # Convert to numpy
    poses_np = poses.squeeze(0).cpu().numpy()  # [T, D]
    
    print(f"  Generated {poses_np.shape[0]} frames in {inference_time:.1f}ms")
    
    return poses_np, inference_time


def save_output(poses: np.ndarray, output_path: str, config: dict):
    """Save generated poses."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if output_path.suffix == '.npy':
        # Save raw numpy
        np.save(output_path, poses)
        print(f"  Saved: {output_path}")
    
    elif output_path.suffix in ['.gif', '.mp4']:
        # Reshape to [T, J, 3]
        num_joints = config['DATA']['NUM_JOINTS']
        use_4d_bone = config['DATA'].get('USE_4D_BONE', True)
        
        if use_4d_bone:
            # Need to convert from 4D bone back to 3D joints
            from signlcm.data import BoneTransform
            transform = BoneTransform(num_joints=num_joints)
            
            poses_tensor = torch.from_numpy(poses).unsqueeze(0).float()
            poses_3d = transform.bones_to_joints(poses_tensor)
            poses_3d = poses_3d.squeeze(0).numpy()
        else:
            poses_3d = poses
        
        # Reshape
        poses_vis = poses_3d.reshape(-1, num_joints, 3)
        
        # Create animation
        create_pose_animation(poses_vis, str(output_path), fps=25)
        print(f"  Saved: {output_path}")
    
    else:
        print(f"  Unknown output format: {output_path.suffix}")


def run_interactive(model, config, device, args):
    """Run interactive demo."""
    print("\n" + "="*60)
    print("SignLCM Interactive Demo")
    print("="*60)
    print(f"Input mode: {args.input_mode}")
    print(f"LCM steps: {args.num_steps}")
    print(f"CFG scale: {args.cfg_scale}")
    print("Type 'quit' to exit")
    print("="*60 + "\n")
    
    while True:
        # Get input
        if args.input_mode == 'gloss':
            prompt = "Enter gloss (e.g., 'HELLO HOW YOU'): "
        else:
            prompt = "Enter text (e.g., 'Hello, how are you?'): "
        
        text = input(prompt).strip()
        
        if text.lower() == 'quit':
            break
        
        if not text:
            continue
        
        # Generate
        print(f"\nGenerating...")
        poses, time_ms = generate_pose(model, text, args, device)
        
        # Save
        output_path = f"outputs/interactive_{int(time.time())}.gif"
        save_output(poses, output_path, config)
        
        print()


def run_benchmark(model, device, args):
    """Run speed benchmark."""
    print("\n" + "="*60)
    print("SignLCM Speed Benchmark")
    print("="*60)
    
    for num_steps in [1, 2, 4]:
        print(f"\nLCM Steps: {num_steps}")
        
        results = model.benchmark_speed(
            seq_len=args.seq_len,
            num_runs=100,
            warmup_runs=10,
            device=device,
        )
        
        print(f"  Mean: {results['mean_ms']:.2f}ms")
        print(f"  Std:  {results['std_ms']:.2f}ms")
        print(f"  Min:  {results['min_ms']:.2f}ms")
        print(f"  Max:  {results['max_ms']:.2f}ms")
        print(f"  FPS:  {results['fps']:.1f}")
    
    # Real-time threshold
    print("\n" + "-"*40)
    print("Real-time threshold: 40ms (25 FPS)")
    if results['mean_ms'] < 40:
        print("✓ Model achieves real-time performance!")
    else:
        print("✗ Model does not achieve real-time performance")


def main():
    args = parse_args()
    
    # Load model
    model, config, device = load_model(args)
    
    # Run mode
    if args.interactive:
        run_interactive(model, config, device, args)
    
    elif args.benchmark:
        run_benchmark(model, device, args)
    
    elif args.input:
        # Single input
        print(f"\nInput: {args.input}")
        poses, time_ms = generate_pose(model, args.input, args, device)
        save_output(poses, args.output, config)
    
    elif args.input_file:
        # Batch processing
        with open(args.input_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        print(f"\nProcessing {len(texts)} inputs...")
        
        os.makedirs(args.output_dir, exist_ok=True)
        
        for i, text in enumerate(texts):
            print(f"\n[{i+1}/{len(texts)}] {text[:50]}...")
            poses, time_ms = generate_pose(model, text, args, device)
            output_path = os.path.join(args.output_dir, f"output_{i:04d}.gif")
            save_output(poses, output_path, config)
    
    else:
        print("Please provide --input, --input_file, --interactive, or --benchmark")


if __name__ == '__main__':
    main()
