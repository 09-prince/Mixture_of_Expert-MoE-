from dataclasses import dataclass
from typing import Optional, Tuple, List

@dataclass
class ModelArgs:
    """
    Configuration class holding all hyperparameters for the Mistral-like model.
    """
    dim: int = 1024                               # Embedding dimension
    n_layers: int = 12                            # Number of transformer layers
    n_heads: int = 16                             # Number of attention heads
    n_kv_heads: Optional[int] = 4                 # Number of key/value heads
    vocab_size: int = 32000                       # Vocabulary size
    multiple_of: int = 256                        # Rounding factor for FFN hidden dim
    ffn_dim_multiplier: Optional[float] = None    # Optional multiplier for FFN hidden dim
    norm_eps: float = 1e-5                        # RMSNorm epsilon

    max_position_embedding: int = 2048            # Max position embeddings
    sliding_window: int = 512                     # Window size for sliding attention

    num_experts: int = 4                          # Number of MoE experts
    num_experts_per_tok: int = 2                  # Experts chosen per token

    max_batch_size: int = 4                       # Maximum batch size
    max_seq_len: int = 512                        # Maximum sequence length

    device: str = None                            # Device (cpu/cuda)
    use_cache: bool = False                       # Cache usage flag
    rope_theta: float = 10000.0                   # RoPE theta parameter
    dropout: float = 0.0                          # Global dropout
    epochs: int = 10                              # No. of epoch