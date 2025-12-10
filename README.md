# SignLCM: Sign Language Latent Consistency Model

Real-time Sign Language Production via Latent Consistency Model

## Features

- **Real-time Generation**: 1-4 step inference for <50ms generation
- **Dual Input Modes**: 
  - **Text-to-Pose (T2P)**: Generate sign language from natural text
  - **Gloss-to-Pose (G2P)**: Generate from gloss annotations
- **Multiple Text Encoders**:
  - **Flan-T5**: Best for complex text understanding (recommended for T2P)
  - **mBART**: Multilingual support, good for German (PHOENIX14T)
  - **CLIP**: General English text
  - **T5/Sentence-T5**: Sentence embeddings
- **4D Bone Representation**: Anatomically consistent poses
- **Three-stage Training**: VAE → Latent Diffusion → Consistency Distillation

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         SignLCM                              │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Text/Gloss ──► Text Encoder ──► Cross-Attention            │
│                 (Flan-T5/mBART/CLIP/T5)      │               │
│                                              ▼               │
│  Noise ──────► LCM Denoiser ◄───────────────────            │
│                     │                                        │
│                     ▼                                        │
│                VAE Decoder ──► 4D Bone ──► 3D Pose          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Installation

```bash
git clone https://github.com/your-repo/SignLCM.git
cd SignLCM
pip install -r requirements.txt
```

## Quick Start

### 1. Train VAE (Phase 1)

```bash
python train.py --config configs/sign_vae.yaml --stage vae
```

### 2. Train Sign Latent Diffusion (Phase 2)

**Text-to-Pose with Flan-T5:**
```bash
python train.py --config configs/sign_ld.yaml \
    --stage sign_ld \
    --input_mode text \
    --text_encoder flan-t5 \
    --vae_ckpt checkpoints/vae/best.ckpt
```

**Gloss-to-Pose with mBART:**
```bash
python train.py --config configs/sign_ld.yaml \
    --stage sign_ld \
    --input_mode gloss \
    --text_encoder mbart \
    --vae_ckpt checkpoints/vae/best.ckpt
```

### 3. Train Sign LCM (Phase 3)

```bash
python train.py --config configs/sign_lcm.yaml \
    --stage sign_lcm \
    --vae_ckpt checkpoints/vae/best.ckpt \
    --teacher_ckpt checkpoints/sign_ld/best.ckpt
```

### 4. Generate Sign Language

```bash
# From text
python demo.py --model_path checkpoints/sign_lcm/best.ckpt \
    --input "Hello, how are you?" \
    --input_mode text \
    --output hello.gif

# From gloss
python demo.py --model_path checkpoints/sign_lcm/best.ckpt \
    --input "HELLO HOW YOU" \
    --input_mode gloss \
    --output hello.gif

# Interactive mode
python demo.py --model_path checkpoints/sign_lcm/best.ckpt --interactive

# Speed benchmark
python demo.py --model_path checkpoints/sign_lcm/best.ckpt --benchmark
```

## Configuration

### Input Mode Selection

In config files, set `INPUT_MODE`:
```yaml
DATA:
  INPUT_MODE: 'text'  # 'text' for T2P, 'gloss' for G2P
```

Or override via command line:
```bash
python train.py --config configs/sign_ld.yaml --input_mode text
```

### Text Encoder Selection

In config files:
```yaml
MODEL:
  TEXT_ENCODER:
    TYPE: 'flan-t5'  # 'clip', 'mbart', 'flan-t5', 't5'
    
    FLAN_T5:
      MODEL_NAME: 'google/flan-t5-base'  # base, large, xl
      EMBED_DIM: 768
      FREEZE: true
```

Or override via command line:
```bash
python train.py --config configs/sign_ld.yaml --text_encoder flan-t5
```

### Text Encoder Comparison

| Encoder | Best For | Languages | Model Size |
|---------|----------|-----------|------------|
| Flan-T5 | Complex text understanding | English | 250M-3B |
| mBART | Multilingual, Gloss | Multi (25 languages) | 610M |
| CLIP | Simple descriptions | English | 400M |
| T5 | Sentence embeddings | English | 110M-770M |

**Recommendations:**
- **Text-to-Pose (English)**: Flan-T5
- **Gloss-to-Pose**: mBART or T5
- **PHOENIX14T (German)**: mBART with `src_lang='de_DE'`

## Project Structure

```
SignLCM/
├── configs/
│   ├── sign_vae.yaml        # VAE training config
│   ├── sign_ld.yaml         # Latent Diffusion config
│   └── sign_lcm.yaml        # LCM config
├── signlcm/
│   ├── data/
│   │   ├── dataset.py       # Dataset with T2P/G2P support
│   │   └── bone_transform.py # 4D Bone representation
│   ├── models/
│   │   ├── vae/             # Sign VAE
│   │   ├── text_encoder/    # CLIP/mBART/Flan-T5/T5
│   │   ├── diffusion/       # Sign Latent Diffusion
│   │   └── lcm/             # Latent Consistency Model
│   └── utils/               # Training utilities
├── train.py                 # Training script
├── demo.py                  # Inference & demo
└── requirements.txt
```

## Data Format

Compatible with PHOENIX14T format:
```
data/phoenix14t/
├── train.txt      # Text sentences
├── train.gloss    # Gloss annotations
├── train.skels    # Skeleton poses (space-separated)
└── train.files    # File identifiers
```

## Performance

| Model | Steps | Inference Time | FPS |
|-------|-------|----------------|-----|
| SignLD (DDIM-50) | 50 | ~500ms | 2 |
| SignLCM | 4 | ~80ms | 12 |
| SignLCM | 2 | ~45ms | 22 |
| **SignLCM** | **1** | **~25ms** | **40** |

## Citation

```bibtex
@article{signlcm2024,
  title={SignLCM: Real-time Sign Language Production via Latent Consistency Model},
  author={...},
  year={2024}
}
```

## References

- [MotionLCM](https://github.com/Dai-Wenxun/MotionLCM)
- [Sign-IDD](https://github.com/NaVi-start/Sign-IDD)
- [Progressive Transformers for SLP](https://github.com/BenSaunders27/ProgressiveTransformersSLP)
- [Latent Consistency Models](https://arxiv.org/abs/2310.04378)

## License

MIT License
