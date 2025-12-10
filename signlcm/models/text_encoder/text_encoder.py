"""
Text Encoder Module for SignLCM

Supports multiple text encoder backends:
- CLIP: For general text understanding
- mBART: For multilingual and gloss encoding
- Flan-T5: For instruction-following and better text understanding
- T5/Sentence-T5: For sentence embeddings

Usage:
    encoder = create_text_encoder(config)
    embeddings = encoder(texts)  # List of strings -> [B, seq_len, dim]
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Union, Tuple
from abc import ABC, abstractmethod


class BaseTextEncoder(ABC, nn.Module):
    """Abstract base class for text encoders."""
    
    def __init__(self, embed_dim: int, max_length: int = 77):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
    
    @abstractmethod
    def encode(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text strings to embeddings.
        
        Args:
            texts: List of text strings
            
        Returns:
            embeddings: [B, seq_len, embed_dim] or [B, embed_dim]
        """
        pass
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        return self.encode(texts)
    
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class CLIPTextEncoder(BaseTextEncoder):
    """
    CLIP Text Encoder for general text understanding.
    
    Good for: English text, general descriptions
    """
    
    def __init__(
        self,
        model_name: str = 'ViT-L/14',
        embed_dim: int = 768,
        max_length: int = 77,
        freeze: bool = True,
        device: str = 'cuda'
    ):
        super().__init__(embed_dim, max_length)
        
        try:
            import clip
        except ImportError:
            raise ImportError("Please install CLIP: pip install git+https://github.com/openai/CLIP.git")
        
        self.clip_model, self.preprocess = clip.load(model_name, device=device)
        self.tokenizer = clip.tokenize
        
        if freeze:
            for param in self.clip_model.parameters():
                param.requires_grad = False
        
        # Project to target dimension if needed
        clip_dim = self.clip_model.text_projection.shape[1]
        if clip_dim != embed_dim:
            self.projection = nn.Linear(clip_dim, embed_dim)
        else:
            self.projection = nn.Identity()
    
    def encode(self, texts: List[str]) -> torch.Tensor:
        """Encode texts using CLIP."""
        device = self.device
        
        # Tokenize
        tokens = self.tokenizer(texts, truncate=True).to(device)
        
        # Get features
        with torch.no_grad() if not self.training else torch.enable_grad():
            features = self.clip_model.encode_text(tokens)
        
        # Project
        features = self.projection(features.float())
        
        # Return as [B, 1, D] for compatibility
        return features.unsqueeze(1)
    
    def encode_with_hidden(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get both pooled and sequence features."""
        device = self.device
        tokens = self.tokenizer(texts, truncate=True).to(device)
        
        with torch.no_grad() if not self.training else torch.enable_grad():
            # Get transformer outputs
            x = self.clip_model.token_embedding(tokens)
            x = x + self.clip_model.positional_embedding
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.clip_model.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = self.clip_model.ln_final(x)
            
            # Pooled features
            pooled = x[torch.arange(x.shape[0]), tokens.argmax(dim=-1)]
            pooled = pooled @ self.clip_model.text_projection
        
        sequence = self.projection(x.float())
        pooled = self.projection(pooled.float())
        
        return sequence, pooled


class MBARTTextEncoder(BaseTextEncoder):
    """
    mBART Text Encoder for multilingual text and glosses.
    
    Good for: German text (PHOENIX14T), glosses, multilingual
    """
    
    def __init__(
        self,
        model_name: str = 'facebook/mbart-large-cc25',
        embed_dim: int = 1024,
        max_length: int = 128,
        freeze: bool = False,
        finetune_layers: int = 2,
        src_lang: str = 'de_DE',  # German for PHOENIX14T
    ):
        super().__init__(embed_dim, max_length)
        
        try:
            from transformers import MBartModel, MBart50TokenizerFast
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
        
        self.model = MBartModel.from_pretrained(model_name)
        self.tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
        self.tokenizer.src_lang = src_lang
        
        # Get actual embedding dimension
        model_dim = self.model.config.d_model
        
        # Freeze layers
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        elif finetune_layers > 0:
            # Freeze all except last N layers
            for param in self.model.parameters():
                param.requires_grad = False
            
            # Unfreeze last N encoder layers
            for layer in self.model.encoder.layers[-finetune_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
        
        # Projection layer
        if model_dim != embed_dim:
            self.projection = nn.Linear(model_dim, embed_dim)
        else:
            self.projection = nn.Identity()
    
    def encode(self, texts: List[str]) -> torch.Tensor:
        """Encode texts using mBART."""
        device = self.device
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(device)
        
        # Encode
        outputs = self.model.encoder(
            input_ids=encoded['input_ids'],
            attention_mask=encoded['attention_mask'],
            return_dict=True
        )
        
        # Get sequence features
        hidden_states = outputs.last_hidden_state  # [B, seq_len, D]
        
        # Project
        hidden_states = self.projection(hidden_states)
        
        return hidden_states
    
    def encode_pooled(self, texts: List[str]) -> torch.Tensor:
        """Get mean-pooled features."""
        device = self.device
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(device)
        
        outputs = self.model.encoder(
            input_ids=encoded['input_ids'],
            attention_mask=encoded['attention_mask'],
            return_dict=True
        )
        
        hidden_states = outputs.last_hidden_state
        attention_mask = encoded['attention_mask'].unsqueeze(-1)
        
        # Mean pooling
        pooled = (hidden_states * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        pooled = self.projection(pooled)
        
        return pooled


class FlanT5TextEncoder(BaseTextEncoder):
    """
    Flan-T5 Text Encoder for instruction-following and text understanding.
    
    Good for: English text, complex instructions, nuanced descriptions
    Variants: flan-t5-small, flan-t5-base, flan-t5-large, flan-t5-xl
    """
    
    def __init__(
        self,
        model_name: str = 'google/flan-t5-base',
        embed_dim: int = 768,
        max_length: int = 256,
        freeze: bool = True,
        use_encoder_only: bool = True,
    ):
        super().__init__(embed_dim, max_length)
        
        try:
            from transformers import T5EncoderModel, T5Tokenizer
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
        
        self.use_encoder_only = use_encoder_only
        
        if use_encoder_only:
            self.model = T5EncoderModel.from_pretrained(model_name)
        else:
            from transformers import T5Model
            self.model = T5Model.from_pretrained(model_name)
        
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        
        # Get model dimension
        model_dim = self.model.config.d_model
        
        # Freeze if specified
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Projection layer
        if model_dim != embed_dim:
            self.projection = nn.Linear(model_dim, embed_dim)
        else:
            self.projection = nn.Identity()
        
        self.model_dim = model_dim
    
    def encode(self, texts: List[str]) -> torch.Tensor:
        """Encode texts using Flan-T5 encoder."""
        device = self.device
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(device)
        
        # Encode
        if self.use_encoder_only:
            outputs = self.model(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                return_dict=True
            )
            hidden_states = outputs.last_hidden_state
        else:
            outputs = self.model.encoder(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                return_dict=True
            )
            hidden_states = outputs.last_hidden_state
        
        # Project
        hidden_states = self.projection(hidden_states)
        
        return hidden_states
    
    def encode_pooled(self, texts: List[str], pooling: str = 'mean') -> torch.Tensor:
        """
        Get pooled features.
        
        Args:
            texts: List of text strings
            pooling: 'mean', 'max', or 'first'
        """
        device = self.device
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(device)
        
        if self.use_encoder_only:
            outputs = self.model(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                return_dict=True
            )
        else:
            outputs = self.model.encoder(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                return_dict=True
            )
        
        hidden_states = outputs.last_hidden_state
        attention_mask = encoded['attention_mask'].unsqueeze(-1)
        
        if pooling == 'mean':
            pooled = (hidden_states * attention_mask).sum(dim=1) / (attention_mask.sum(dim=1) + 1e-8)
        elif pooling == 'max':
            hidden_states = hidden_states.masked_fill(~attention_mask.bool(), float('-inf'))
            pooled = hidden_states.max(dim=1)[0]
        elif pooling == 'first':
            pooled = hidden_states[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
        
        pooled = self.projection(pooled)
        
        return pooled


class T5TextEncoder(BaseTextEncoder):
    """
    Sentence-T5 Text Encoder for sentence embeddings.
    
    Good for: Sentence-level embeddings, semantic similarity
    """
    
    def __init__(
        self,
        model_name: str = 'sentence-transformers/sentence-t5-large',
        embed_dim: int = 768,
        max_length: int = 256,
        freeze: bool = True,
    ):
        super().__init__(embed_dim, max_length)
        
        try:
            from transformers import T5EncoderModel, T5Tokenizer
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
        
        self.model = T5EncoderModel.from_pretrained(model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        
        model_dim = self.model.config.d_model
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        
        if model_dim != embed_dim:
            self.projection = nn.Linear(model_dim, embed_dim)
        else:
            self.projection = nn.Identity()
    
    def encode(self, texts: List[str]) -> torch.Tensor:
        """Encode texts using Sentence-T5."""
        device = self.device
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(device)
        
        outputs = self.model(
            input_ids=encoded['input_ids'],
            attention_mask=encoded['attention_mask'],
            return_dict=True
        )
        
        hidden_states = outputs.last_hidden_state
        hidden_states = self.projection(hidden_states)
        
        return hidden_states


class GlossEmbedding(nn.Module):
    """
    Simple embedding layer for gloss tokens.
    
    For when we have a fixed gloss vocabulary and don't need
    pretrained language models.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        max_length: int = 100,
        padding_idx: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.pos_embedding = nn.Embedding(max_length, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        self.embed_dim = embed_dim
        self.max_length = max_length
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Embed gloss tokens.
        
        Args:
            token_ids: [B, seq_len] - Token indices
            
        Returns:
            embeddings: [B, seq_len, embed_dim]
        """
        B, L = token_ids.shape
        
        # Token embeddings
        token_emb = self.embedding(token_ids)  # [B, L, D]
        
        # Position embeddings
        positions = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, -1)
        pos_emb = self.pos_embedding(positions)  # [B, L, D]
        
        # Combine
        embeddings = token_emb + pos_emb
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


# Default configurations for each encoder type
DEFAULT_ENCODER_CONFIGS = {
    'clip': {
        'MODEL_NAME': 'ViT-L/14',
        'EMBED_DIM': 768,
        'FREEZE': True,
    },
    'mbart': {
        'MODEL_NAME': 'facebook/mbart-large-cc25',
        'EMBED_DIM': 1024,
        'FREEZE': True,
        'FINETUNE_LAYERS': 2,
    },
    'flan-t5': {
        'MODEL_NAME': 'google/flan-t5-base',
        'EMBED_DIM': 768,
        'FREEZE': True,
        'USE_ENCODER_ONLY': True,
    },
    't5': {
        'MODEL_NAME': 'sentence-transformers/sentence-t5-large',
        'EMBED_DIM': 768,
        'FREEZE': True,
    },
    'gloss_embedding': {
        'EMBED_DIM': 512,
    },
}


class TextEncoderWrapper(nn.Module):
    """
    Unified wrapper for all text encoders.
    
    Handles both text and gloss inputs based on configuration.
    """
    
    def __init__(
        self,
        config: Dict,
        vocab_size: Optional[int] = None,
    ):
        super().__init__()
        
        enc_config = config['MODEL'].get('TEXT_ENCODER', {})
        self.encoder_type = enc_config.get('TYPE', 'flan-t5').lower()
        self.input_mode = config['DATA'].get('INPUT_MODE', 'text')
        
        # Helper function to get config with defaults
        def get_encoder_config(enc_type: str, key: str) -> Dict:
            """Get encoder-specific config with fallback to defaults."""
            user_cfg = enc_config.get(key, {})
            default_cfg = DEFAULT_ENCODER_CONFIGS.get(enc_type, {})
            # Merge: user config overrides defaults
            merged = {**default_cfg, **user_cfg}
            return merged
        
        # Create encoder based on type
        if self.encoder_type == 'clip':
            cfg = get_encoder_config('clip', 'CLIP')
            self.encoder = CLIPTextEncoder(
                model_name=cfg['MODEL_NAME'],
                embed_dim=cfg['EMBED_DIM'],
                freeze=cfg['FREEZE'],
            )
            self.embed_dim = cfg['EMBED_DIM']
            
        elif self.encoder_type == 'mbart':
            cfg = get_encoder_config('mbart', 'MBART')
            self.encoder = MBARTTextEncoder(
                model_name=cfg['MODEL_NAME'],
                embed_dim=cfg['EMBED_DIM'],
                freeze=cfg['FREEZE'],
                finetune_layers=cfg.get('FINETUNE_LAYERS', 2),
            )
            self.embed_dim = cfg['EMBED_DIM']
            
        elif self.encoder_type == 'flan-t5':
            cfg = get_encoder_config('flan-t5', 'FLAN_T5')
            self.encoder = FlanT5TextEncoder(
                model_name=cfg['MODEL_NAME'],
                embed_dim=cfg['EMBED_DIM'],
                freeze=cfg['FREEZE'],
                use_encoder_only=cfg.get('USE_ENCODER_ONLY', True),
            )
            self.embed_dim = cfg['EMBED_DIM']
            
        elif self.encoder_type == 't5':
            cfg = get_encoder_config('t5', 'T5')
            self.encoder = T5TextEncoder(
                model_name=cfg['MODEL_NAME'],
                embed_dim=cfg['EMBED_DIM'],
                freeze=cfg['FREEZE'],
            )
            self.embed_dim = cfg['EMBED_DIM']
            
        elif self.encoder_type == 'gloss_embedding':
            assert vocab_size is not None, "vocab_size required for gloss_embedding"
            cfg = get_encoder_config('gloss_embedding', 'GLOSS_EMBEDDING')
            self.encoder = GlossEmbedding(
                vocab_size=vocab_size,
                embed_dim=cfg.get('EMBED_DIM', 512),
            )
            self.embed_dim = cfg.get('EMBED_DIM', 512)
            
        else:
            raise ValueError(f"Unknown encoder type: {self.encoder_type}")
        
        print(f"Created text encoder: {self.encoder_type}, embed_dim: {self.embed_dim}")
    
    def forward(
        self,
        texts: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode text or gloss tokens.
        
        Args:
            texts: List of text strings (for pretrained encoders)
            token_ids: Token indices (for gloss embedding)
            
        Returns:
            embeddings: [B, seq_len, embed_dim]
        """
        if self.encoder_type == 'gloss_embedding':
            assert token_ids is not None, "token_ids required for gloss_embedding"
            return self.encoder(token_ids)
        else:
            assert texts is not None, "texts required for pretrained encoders"
            return self.encoder.encode(texts)
    
    def get_pooled(
        self,
        texts: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get pooled (sentence-level) embeddings."""
        if hasattr(self.encoder, 'encode_pooled'):
            return self.encoder.encode_pooled(texts)
        else:
            # Mean pooling fallback
            embeddings = self.forward(texts, token_ids)
            return embeddings.mean(dim=1)


def create_text_encoder(config: Dict, vocab_size: Optional[int] = None) -> TextEncoderWrapper:
    """
    Factory function to create text encoder from config.
    
    Args:
        config: Configuration dictionary
        vocab_size: Vocabulary size (for gloss_embedding type)
        
    Returns:
        TextEncoderWrapper instance
    """
    return TextEncoderWrapper(config, vocab_size)


if __name__ == "__main__":
    # Test text encoders
    print("Testing Text Encoders...")
    
    # Test config
    config = {
        'DATA': {'INPUT_MODE': 'text'},
        'MODEL': {
            'TEXT_ENCODER': {
                'TYPE': 'flan-t5',
                'CLIP': {'MODEL_NAME': 'ViT-L/14', 'EMBED_DIM': 768, 'FREEZE': True},
                'MBART': {'MODEL_NAME': 'facebook/mbart-large-cc25', 'EMBED_DIM': 1024, 'FREEZE': True},
                'FLAN_T5': {'MODEL_NAME': 'google/flan-t5-base', 'EMBED_DIM': 768, 'FREEZE': True, 'USE_ENCODER_ONLY': True},
                'T5': {'MODEL_NAME': 'sentence-transformers/sentence-t5-large', 'EMBED_DIM': 768, 'FREEZE': True},
            }
        }
    }
    
    print("Text encoder module loaded successfully!")
    print("Available encoders: CLIP, mBART, Flan-T5, T5, GlossEmbedding")
