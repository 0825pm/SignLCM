"""
SignLCM Dataset Module

Supports:
- Text-to-Pose (T2P) and Gloss-to-Pose (G2P) modes
- 4D Bone Representation
- PHOENIX14T, How2Sign, USTC-CSL datasets
- Compatible with existing SignMamba data format
"""

import os
import io
import sys
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

# Try to import torchtext (for backward compatibility with SignMamba)
try:
    from torchtext import data
    from torchtext.data import Dataset as TorchtextDataset, Iterator
    TORCHTEXT_AVAILABLE = True
except ImportError:
    TORCHTEXT_AVAILABLE = False
    print("Warning: torchtext not available. Using PyTorch Dataset only.")

from .bone_transform import BoneTransform


# Constants
PAD_TOKEN = '<pad>'
UNK_TOKEN = '<unk>'
EOS_TOKEN = '</s>'
BOS_TOKEN = '<s>'
TARGET_PAD = 0.0


class SignLCMDataset(Dataset):
    """
    PyTorch Dataset for Sign Language Production.
    
    Supports both Text-to-Pose and Gloss-to-Pose modes.
    """
    
    def __init__(
        self,
        data_path: str,
        src_ext: str = 'txt',
        trg_ext: str = 'skels',
        gloss_ext: str = 'gloss',
        files_ext: str = 'files',
        input_mode: str = 'text',  # 'text' or 'gloss'
        trg_size: int = 150,       # joints * 3
        num_joints: int = 50,
        skip_frames: int = 1,
        max_seq_length: int = 300,
        use_4d_bone: bool = True,
        use_counter: bool = True,
        transform: Optional[Any] = None,
        split: str = 'train',
    ):
        """
        Initialize SignLCM Dataset.
        
        Args:
            data_path: Path to data directory (without split suffix)
            src_ext: Source file extension (text sentences)
            trg_ext: Target file extension (skeleton poses)
            gloss_ext: Gloss file extension
            files_ext: File identifiers extension
            input_mode: 'text' for Text-to-Pose, 'gloss' for Gloss-to-Pose
            trg_size: Target dimension per frame (joints * 3)
            num_joints: Number of skeleton joints
            skip_frames: Skip every N frames
            max_seq_length: Maximum sequence length
            use_4d_bone: Convert to 4D bone representation
            use_counter: Include counter value (Progressive Transformer)
            transform: Optional data transform
            split: 'train', 'dev', or 'test'
        """
        super().__init__()
        
        self.data_path = data_path
        self.input_mode = input_mode
        self.trg_size = trg_size
        self.num_joints = num_joints
        self.skip_frames = skip_frames
        self.max_seq_length = max_seq_length
        self.use_4d_bone = use_4d_bone
        self.use_counter = use_counter
        self.transform = transform
        self.split = split
        
        # 4D/7D Bone transformer (Sign-IDD style: 7D = xyz + length + direction)
        if use_4d_bone:
            self.bone_transform = BoneTransform(num_joints=num_joints)
            self.bone_dim = num_joints * 7  # 50 * 7 = 350 (Sign-IDD style)
        else:
            self.bone_transform = None
            self.bone_dim = trg_size  # 150 (original 3D)
        
        # File paths
        self.src_path = f"{data_path}.{src_ext}"
        self.trg_path = f"{data_path}.{trg_ext}"
        self.gloss_path = f"{data_path}.{gloss_ext}"
        self.files_path = f"{data_path}.{files_ext}"
        
        # Load data
        self.examples = self._load_data()
        
        # Build vocabulary
        self.src_vocab = self._build_vocab()
        
        print(f"Loaded {len(self.examples)} examples from {data_path}")
        print(f"Input mode: {input_mode}, 4D Bone: {use_4d_bone}")
    
    def _load_data(self) -> List[Dict]:
        """Load parallel data files."""
        examples = []
        
        # Determine source based on input mode
        if self.input_mode == 'gloss' and os.path.exists(self.gloss_path):
            src_file_path = self.gloss_path
        else:
            src_file_path = self.src_path
        
        # Check file existence
        if not os.path.exists(src_file_path):
            raise FileNotFoundError(f"Source file not found: {src_file_path}")
        if not os.path.exists(self.trg_path):
            raise FileNotFoundError(f"Target file not found: {self.trg_path}")
        
        # Load text (for both modes, keep original text for reference)
        text_lines = []
        if os.path.exists(self.src_path):
            with io.open(self.src_path, 'r', encoding='utf-8') as f:
                text_lines = [line.strip() for line in f]
        
        # Load gloss (if available)
        gloss_lines = []
        if os.path.exists(self.gloss_path):
            with io.open(self.gloss_path, 'r', encoding='utf-8') as f:
                gloss_lines = [line.strip() for line in f]
        
        # Load source (based on input_mode)
        with io.open(src_file_path, 'r', encoding='utf-8') as f:
            src_lines = [line.strip() for line in f]
        
        # Load target
        with io.open(self.trg_path, 'r', encoding='utf-8') as f:
            trg_lines = [line.strip() for line in f]
        
        # Load file identifiers
        files_lines = []
        if os.path.exists(self.files_path):
            with io.open(self.files_path, 'r', encoding='utf-8') as f:
                files_lines = [line.strip() for line in f]
        else:
            files_lines = [f"seq_{i}" for i in range(len(src_lines))]
        
        # Process each example
        for idx, (src, trg, file_id) in enumerate(zip(src_lines, trg_lines, files_lines)):
            # Skip empty lines
            if not src or not trg:
                continue
            
            # Parse target skeleton
            trg_values = trg.split(' ')
            if len(trg_values) <= 1:
                continue
            
            # Convert to float
            try:
                trg_values = [float(v) + 1e-8 for v in trg_values]
            except ValueError:
                continue
            
            # Split into frames
            frame_size = self.trg_size + (1 if self.use_counter else 0)
            frames = []
            for i in range(0, len(trg_values), frame_size * self.skip_frames):
                frame = trg_values[i:i + frame_size]
                if len(frame) == frame_size:
                    frames.append(frame)
            
            if len(frames) == 0:
                continue
            
            # Skip if too long
            if len(frames) > self.max_seq_length:
                frames = frames[:self.max_seq_length]
            
            example = {
                'src': src,
                'src_tokens': src.split(),
                'trg_frames': frames,
                'file_id': file_id,
                'text': text_lines[idx] if idx < len(text_lines) else src,
                'gloss': gloss_lines[idx] if idx < len(gloss_lines) else '',
            }
            
            examples.append(example)
        
        return examples
    
    def _build_vocab(self) -> Dict[str, int]:
        """Build source vocabulary from training data."""
        vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, BOS_TOKEN: 2, EOS_TOKEN: 3}
        
        for example in self.examples:
            for token in example['src_tokens']:
                if token not in vocab:
                    vocab[token] = len(vocab)
        
        return vocab
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        
        # Source tokens to indices
        src_indices = [self.src_vocab.get(t, self.src_vocab[UNK_TOKEN]) 
                      for t in example['src_tokens']]
        src_indices.append(self.src_vocab[EOS_TOKEN])
        src_tensor = torch.tensor(src_indices, dtype=torch.long)
        
        # Target frames
        frames = example['trg_frames']
        trg_tensor = torch.tensor(frames, dtype=torch.float32)  # [T, D+1]
        
        # Separate counter if used
        if self.use_counter:
            counter = trg_tensor[:, -1:]  # [T, 1]
            pose = trg_tensor[:, :-1]     # [T, D]
        else:
            counter = None
            pose = trg_tensor
        
        # Convert to 7D bone if enabled (Sign-IDD style)
        if self.use_4d_bone and self.bone_transform is not None:
            # Input: [T, 150] -> [1, T, 150]
            T = pose.shape[0]
            pose_3d = pose.unsqueeze(0)  # [1, T, 150]
            bone_7d = self.bone_transform.joints_to_bones(pose_3d)  # [1, T, 350]
            bone_7d = bone_7d.squeeze(0)  # [T, 350]
            
            output_pose = bone_7d
        else:
            output_pose = pose
        
        result = {
            'src': src_tensor,
            'src_text': example['src'],
            'text': example['text'],
            'gloss': example['gloss'],
            'trg': output_pose,
            'trg_3d': pose,  # Keep original 3D for loss computation
            'length': output_pose.shape[0],
            'file_id': example['file_id'],
        }
        
        if counter is not None:
            result['counter'] = counter
        
        # Apply transform if provided
        if self.transform is not None:
            result = self.transform(result)
        
        return result
    
    def get_vocab_size(self) -> int:
        """Return vocabulary size."""
        return len(self.src_vocab)


def collate_fn(
    batch: List[Dict],
    pad_value: float = 0.0,
    return_mask: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.
    
    Pads sequences to the same length within a batch.
    """
    # Get max lengths
    max_src_len = max(item['src'].shape[0] for item in batch)
    max_trg_len = max(item['trg'].shape[0] for item in batch)
    
    batch_size = len(batch)
    trg_dim = batch[0]['trg'].shape[-1]
    trg_3d_dim = batch[0]['trg_3d'].shape[-1]
    
    # Initialize padded tensors
    src_padded = torch.zeros(batch_size, max_src_len, dtype=torch.long)
    trg_padded = torch.full((batch_size, max_trg_len, trg_dim), pad_value)
    trg_3d_padded = torch.full((batch_size, max_trg_len, trg_3d_dim), pad_value)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    src_lengths = torch.zeros(batch_size, dtype=torch.long)
    
    # Masks
    src_mask = torch.zeros(batch_size, max_src_len, dtype=torch.bool)
    trg_mask = torch.zeros(batch_size, max_trg_len, dtype=torch.bool)
    
    # Lists for non-tensor items
    src_texts = []
    texts = []
    glosses = []
    file_ids = []
    
    for i, item in enumerate(batch):
        src_len = item['src'].shape[0]
        trg_len = item['trg'].shape[0]
        
        # Pad source
        src_padded[i, :src_len] = item['src']
        src_lengths[i] = src_len
        src_mask[i, :src_len] = True
        
        # Pad target
        trg_padded[i, :trg_len] = item['trg']
        trg_3d_padded[i, :trg_len] = item['trg_3d']
        lengths[i] = trg_len
        trg_mask[i, :trg_len] = True
        
        # Collect strings
        src_texts.append(item['src_text'])
        texts.append(item['text'])
        glosses.append(item['gloss'])
        file_ids.append(item['file_id'])
    
    result = {
        'src': src_padded,
        'src_lengths': src_lengths,
        'src_mask': src_mask,
        'src_text': src_texts,
        'text': texts,
        'gloss': glosses,
        'trg': trg_padded,
        'trg_3d': trg_3d_padded,
        'trg_mask': trg_mask,
        'lengths': lengths,
        'file_ids': file_ids,
    }
    
    return result


def create_dataloader(
    config: Dict,
    split: str = 'train',
    shuffle: bool = None,
) -> DataLoader:
    """
    Create DataLoader from config.
    
    Args:
        config: Configuration dictionary
        split: 'train', 'dev', or 'test'
        shuffle: Override shuffle setting
    """
    data_cfg = config['DATA']
    
    # Determine data path
    if split == 'train':
        data_path = data_cfg['TRAIN_PATH']
    elif split == 'dev':
        data_path = data_cfg['DEV_PATH']
    else:
        data_path = data_cfg['TEST_PATH']
    
    # Create dataset
    dataset = SignLCMDataset(
        data_path=data_path,
        src_ext=data_cfg.get('SRC_LANG', 'txt'),
        trg_ext=data_cfg.get('TRG_LANG', 'skels'),
        gloss_ext=data_cfg.get('GLOSS_LANG', 'gloss'),
        files_ext=data_cfg.get('FILES_LANG', 'files'),
        input_mode=data_cfg.get('INPUT_MODE', 'text'),
        trg_size=data_cfg.get('TRG_SIZE', 150),
        num_joints=data_cfg.get('NUM_JOINTS', 50),
        skip_frames=data_cfg.get('SKIP_FRAMES', 1),
        max_seq_length=data_cfg.get('MAX_SENT_LENGTH', 300),
        use_4d_bone=data_cfg.get('USE_4D_BONE', True),
        use_counter=data_cfg.get('USE_COUNTER', True),
        split=split,
    )
    
    # Shuffle setting
    if shuffle is None:
        shuffle = (split == 'train')
    
    # Batch size
    batch_size = config['TRAINING']['BATCH_SIZE'] if split == 'train' else config['EVAL']['BATCH_SIZE']
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config['TRAINING'].get('NUM_WORKERS', 4),
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=(split == 'train'),
    )
    
    return dataloader


# ============================================================
# Legacy torchtext-based Dataset (for SignMamba compatibility)
# ============================================================

if TORCHTEXT_AVAILABLE:
    class SignProdDatasetLegacy(data.Dataset):
        """
        Legacy torchtext-based dataset for backward compatibility.
        
        Compatible with existing SignMamba training scripts.
        """
        
        def __init__(
            self,
            path: str,
            exts: Tuple[str, str, str],
            fields: Tuple,
            trg_size: int,
            input_mode: str = 'text',
            skip_frames: int = 1,
            **kwargs
        ):
            """
            Create SignProdDataset.
            
            Args:
                path: Common prefix of paths to data files
                exts: Tuple of (src_ext, trg_ext, files_ext) or 
                      (src_ext, trg_ext, files_ext, gloss_ext) for gloss mode
                fields: Tuple of fields for each data type
                trg_size: Target dimension per frame
                input_mode: 'text' or 'gloss'
                skip_frames: Skip every N frames
            """
            if not isinstance(fields[0], (tuple, list)):
                if len(fields) >= 4:
                    fields = [
                        ('src', fields[0]),
                        ('trg', fields[1]),
                        ('file_paths', fields[2]),
                        ('text', fields[3])
                    ]
                else:
                    fields = [
                        ('src', fields[0]),
                        ('trg', fields[1]),
                        ('file_paths', fields[2])
                    ]
            
            # Expand paths
            paths = [os.path.expanduser(path + x) for x in exts[:3]]
            src_path, trg_path, file_path = paths[0], paths[1], paths[2]
            
            # Gloss path (optional)
            gloss_path = None
            if len(exts) >= 4:
                gloss_path = os.path.expanduser(path + exts[3])
            
            examples = []
            
            # Determine which source to use
            if input_mode == 'gloss' and gloss_path and os.path.exists(gloss_path):
                actual_src_path = gloss_path
            else:
                actual_src_path = src_path
            
            with io.open(actual_src_path, mode='r', encoding='utf-8') as src_file, \
                 io.open(trg_path, mode='r', encoding='utf-8') as trg_file, \
                 io.open(file_path, mode='r', encoding='utf-8') as files_file:
                
                # Also open original text file for reference
                text_file = None
                if input_mode == 'gloss' and os.path.exists(src_path):
                    text_file = io.open(src_path, mode='r', encoding='utf-8')
                
                for src_line, trg_line, files_line in zip(src_file, trg_file, files_file):
                    src_line = src_line.strip()
                    trg_line = trg_line.strip()
                    files_line = files_line.strip()
                    
                    # Get original text
                    text_line = src_line
                    if text_file:
                        text_line = text_file.readline().strip()
                    
                    # Parse target
                    trg_values = trg_line.split(' ')
                    if len(trg_values) <= 1:
                        continue
                    
                    trg_values = [(float(v) + 1e-8) for v in trg_values]
                    trg_frames = [
                        trg_values[i:i + trg_size]
                        for i in range(0, len(trg_values), trg_size * skip_frames)
                    ]
                    
                    if src_line and trg_frames:
                        example_data = [src_line, trg_frames, files_line]
                        if len(fields) >= 4:
                            example_data.append(text_line)
                        
                        examples.append(data.Example.fromlist(example_data, fields))
                
                if text_file:
                    text_file.close()
            
            super(SignProdDatasetLegacy, self).__init__(examples, fields, **kwargs)


def load_data_legacy(cfg: Dict):
    """
    Load data using legacy torchtext format.
    
    For backward compatibility with SignMamba.
    """
    if not TORCHTEXT_AVAILABLE:
        raise ImportError("torchtext is required for legacy data loading")
    
    data_cfg = cfg['DATA']
    
    src_lang = data_cfg['SRC_LANG']
    trg_lang = data_cfg['TRG_LANG']
    files_lang = data_cfg.get('FILES_LANG', 'files')
    gloss_lang = data_cfg.get('GLOSS_LANG', 'gloss')
    
    train_path = data_cfg['TRAIN_PATH']
    dev_path = data_cfg['DEV_PATH']
    test_path = data_cfg['TEST_PATH']
    
    input_mode = data_cfg.get('INPUT_MODE', 'text')
    trg_size = data_cfg.get('TRG_SIZE', 150) + 1  # +1 for counter
    skip_frames = data_cfg.get('SKIP_FRAMES', 1)
    max_sent_length = data_cfg.get('MAX_SENT_LENGTH', 300)
    
    # Tokenizer
    tok_fun = lambda s: s.split()
    
    # Source field
    src_field = data.Field(
        init_token=None,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        tokenize=tok_fun,
        batch_first=True,
        lower=False,
        unk_token=UNK_TOKEN,
        include_lengths=True
    )
    
    # Files field
    files_field = data.RawField()
    text_field = data.RawField()
    
    # Target preprocessing
    def tokenize_features(features):
        features = np.array(features).astype(float)
        features = torch.as_tensor(features)
        ft_list = torch.split(features, 1, dim=0)
        return [ft.squeeze() for ft in ft_list]
    
    def stack_features(features, _):
        return torch.stack([torch.stack(ft, dim=0) for ft in features], dim=0)
    
    # Target field
    reg_trg_field = data.Field(
        sequential=True,
        use_vocab=False,
        dtype=torch.float32,
        batch_first=True,
        include_lengths=False,
        pad_token=torch.ones((trg_size,)) * TARGET_PAD,
        preprocessing=tokenize_features,
        postprocessing=stack_features,
    )
    
    # Extensions based on input mode
    if input_mode == 'gloss':
        exts = ("." + gloss_lang, "." + trg_lang, "." + files_lang, "." + src_lang)
    else:
        exts = ("." + src_lang, "." + trg_lang, "." + files_lang)
    
    fields = (src_field, reg_trg_field, files_field, text_field)
    
    # Create datasets
    train_data = SignProdDatasetLegacy(
        path=train_path,
        exts=exts,
        fields=fields,
        trg_size=trg_size,
        input_mode=input_mode,
        skip_frames=skip_frames,
        filter_pred=lambda x: len(vars(x)['src']) <= max_sent_length
    )
    
    dev_data = SignProdDatasetLegacy(
        path=dev_path,
        exts=exts,
        fields=fields,
        trg_size=trg_size,
        input_mode=input_mode,
        skip_frames=skip_frames
    )
    
    test_data = SignProdDatasetLegacy(
        path=test_path,
        exts=exts,
        fields=fields,
        trg_size=trg_size,
        input_mode=input_mode,
        skip_frames=skip_frames
    )
    
    # Build vocabulary
    src_field.build_vocab(train_data)
    
    return train_data, dev_data, test_data, src_field.vocab, None


if __name__ == "__main__":
    # Test dataset
    print("Testing SignLCMDataset...")
    
    # Create dummy config
    config = {
        'DATA': {
            'TRAIN_PATH': 'data/phoenix14t/train',
            'DEV_PATH': 'data/phoenix14t/dev',
            'TEST_PATH': 'data/phoenix14t/test',
            'SRC_LANG': 'txt',
            'TRG_LANG': 'skels',
            'GLOSS_LANG': 'gloss',
            'INPUT_MODE': 'text',
            'TRG_SIZE': 150,
            'NUM_JOINTS': 50,
            'SKIP_FRAMES': 1,
            'MAX_SENT_LENGTH': 300,
            'USE_4D_BONE': True,
            'USE_COUNTER': True,
        },
        'TRAINING': {
            'BATCH_SIZE': 32,
            'NUM_WORKERS': 0,
        },
        'EVAL': {
            'BATCH_SIZE': 32,
        }
    }
    
    print("Dataset module loaded successfully!")
    print(f"Torchtext available: {TORCHTEXT_AVAILABLE}")
