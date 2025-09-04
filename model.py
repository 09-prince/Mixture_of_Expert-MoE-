import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from config import ModelArgs
from typing import Optional, Tuple, List


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, theta: float = 10000.0):
    """
    Precompute rotary position embedding frequencies.
    """
    assert head_dim % 2 == 0, "Dimension must be divisible by 2"
    theta_numerator = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (theta ** (theta_numerator / head_dim)).to(device)
    m = torch.arange(seq_len, device=device)
    freqs = torch.outer(m, theta).float()
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_complex


def apply_rotary_embedding(x: torch.Tensor, freqs_complex: torch.Tensor, device: str):
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
    x_rotated = x_complex * freqs_complex
    x_out = torch.view_as_real(x_rotated)
    x_out = x_out.reshape(*x.shape)
    return x_out.type_as(x).to(device)


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm)
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor):
        return self.weight * self._norm(x.float()).type_as(x)
    

class SlidingWindowAttention(nn.Module):
    """
    Implements sliding window causal attention mechanism.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_heads = args.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = args.dim // args.n_heads
        self.sliding_window = args.sliding_window

        # Projections
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        # Dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)

    def repeat_kv(self, x: torch.Tensor):
        """
        Repeat K/V heads to match query heads
        """
        bs, seq_len, n_kv_heads, head_dim = x.shape
        if self.n_rep == 1:
            return x
        return (
            x[:, :, :, None, :]
            .expand(bs, seq_len, n_kv_heads, self.n_rep, head_dim)
            .reshape(bs, seq_len, n_kv_heads * self.n_rep, head_dim)
        )
    
    def create_sliding_window_mask(self, seq_len: int, device: str):
        """
        Create causal sliding window mask attention.
        """
        mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
        for i in range(seq_len):
            start_pos = max(0, i - self.sliding_window + 1)
            mask[i, start_pos:i+1] = 0.0
        return mask
    
    def forward(self, x: torch.Tensor, freqs_complex: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass for sliding window attention.
        """
        bs, seq_len, _ = x.shape

        # Projections
        xq = self.wq(x).view(bs, seq_len, self.n_heads, self.head_dim)
        xk = self.wk(x).view(bs, seq_len, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(bs, seq_len, self.n_kv_heads, self.head_dim)

        # Apply rotary embeddings
        xq = apply_rotary_embedding(xq, freqs_complex, x.device)
        xk = apply_rotary_embedding(xk, freqs_complex, x.device)

        # Repeat K/V
        keys = self.repeat_kv(xk)
        values = self.repeat_kv(xv)

        # Attention scores
        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        sliding_mask = self.create_sliding_window_mask(seq_len, x.device)
        scores = scores + sliding_mask.unsqueeze(0).unsqueeze(0)

        if attention_mask is not None:
            scores = scores + attention_mask

        # Softmax + dropout
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        scores = self.attn_dropout(scores)

        # Weighted sum
        output = torch.matmul(scores, values)
        output = output.transpose(1, 2).contiguous().view(bs, seq_len, -1)

        # Final projection + dropout
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output
    


class SwiGLUFFN(nn.Module):
    """
    SwiGLU-based Feedforward Network used inside MoE.
    """
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


class OptimizedSparseMoE(nn.Module):
    """
    Mixture of Experts with load balancing loss.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.dim = args.dim

        # Gating
        self.gate = nn.Linear(args.dim, args.num_experts, bias=False)

        # Hidden dimension (rounded)
        hidden_dim = int(2 * args.dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)
        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)

        # Experts
        self.experts = nn.ModuleList([
            SwiGLUFFN(args.dim, hidden_dim, args.dropout)
            for _ in range(self.num_experts)
        ])
        self.load_balance_loss_coef = 0.01

    def compute_load_balance_loss(self, gate_logits: torch.Tensor, selected_experts: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage uniform expert usage.
        """
        gate_probs = F.softmax(gate_logits, dim=-1)
        expert_usage = torch.zeros(self.num_experts, device=gate_logits.device)
        for i in range(self.num_experts):
            expert_usage[i] = (selected_experts == i).float().mean()
        uniform_prob = 1.0 / self.num_experts
        load_balance_loss = torch.sum((expert_usage - uniform_prob) ** 2)
        return self.load_balance_loss_coef * load_balance_loss

    def forward(self, x):
        """
        Forward pass through MoE.
        """
        batch_size, seq_len, dim = x.shape
        x_flat = x.view(-1, dim)  # Flatten tokens
        num_tokens = x_flat.shape[0]

        # Gate logits
        gate_logits = self.gate(x_flat)
        weights, selected_experts = torch.topk(gate_logits, self.num_experts_per_tok, dim=-1)
        weights = F.softmax(weights, dim=-1)

        load_balance_loss = None
        if self.training:
            load_balance_loss = self.compute_load_balance_loss(gate_logits, selected_experts)

        # Dispatch to experts
        output = torch.zeros_like(x_flat)
        flat_experts = selected_experts.view(-1)
        flat_weights = weights.view(-1)
        token_indices = torch.arange(num_tokens, device=x.device).repeat_interleave(self.num_experts_per_tok)

        for expert_idx in range(self.num_experts):
            mask = (flat_experts == expert_idx)
            if mask.any():
                expert_token_indices = token_indices[mask]
                expert_tokens = x_flat[expert_token_indices]
                expert_out = self.experts[expert_idx](expert_tokens)
                output.index_add_(0, expert_token_indices, expert_out * flat_weights[mask].unsqueeze(-1))

        output = output.view(batch_size, seq_len, dim)

        if load_balance_loss is not None:
            return output, load_balance_loss
        return output


class ModelDecoderLayer(nn.Module):
    """
    Single trainsformer decoder layer with sliding attention + MoE FFN.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.self_attention = SlidingWindowAttention(args)
        self.mlp = OptimizedSparseMoE(args)
        self.input_layernorm = RMSNorm(args.dim, eps=args.norm_eps)
        self.post_attention_layernorm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x: torch.Tensor, freqs_complex: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        attn_out = self.self_attention(self.input_layernorm(x), freqs_complex, attention_mask)
        h = x + attn_out  # Residual connection

        mlp_out = self.mlp(self.post_attention_layernorm(h))
        if isinstance(mlp_out, tuple):
            mlp_output, load_balance_loss = mlp_out
            out = h + mlp_output
            return out, load_balance_loss
        else:
            out = h + mlp_out
            return out
        

class ModelX(nn.Module):
    """
    Full transformer model with MoE layers and sliding window attention
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers

        # Embeddings
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)

        # Layers  (FIXED spelling bug here)
        self.layers = nn.ModuleList([
            ModelDecoderLayer(args) for _ in range(self.n_layers)
        ])

        # Final norm + output
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

        # Precompute RoPE
        self.register_buffer(
            "freqs_complex",
            precompute_theta_pos_frequencies(
                args.dim // args.n_heads,
                args.max_seq_len * 2,
                args.device or "cpu",
                args.rope_theta
            ),
            persistent=False
        )

    def forward(self, tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass of the full model
        """
        batch_size, seq_len = tokens.shape
        h = self.tok_embeddings(tokens)
        freqs_complex = self.freqs_complex[:seq_len]
        total_load_balance_loss = 0.0

        for layer in self.layers:  # <-- fixed reference here
            result = layer(h, freqs_complex, attention_mask)
            if isinstance(result, tuple):
                h, load_balance_loss = result
                total_load_balance_loss += load_balance_loss
            else:
                h = result
        
        h = self.norm(h)
        logits = self.output(h)

        if self.training and total_load_balance_loss > 0:
            return logits, total_load_balance_loss
        return logits
