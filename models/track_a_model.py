"""
ResearchGPT - Track A: Configurable Decoder-Only Transformer (GPT Architecture)
================================================================================
Author: Senior LLM Engineer & Researcher
Purpose: Production-grade educational & research implementation of a GPT decoder.

Features:
- Token and learned/rotary positional embeddings
- Configurable Normalization: Pre-LayerNorm or RMSNorm
- Causal Multi-Head Self-Attention with explicit lower-triangular causal mask
- Feed-Forward Network with GELU activation
- Cross-Entropy Loss computation with ignore_index support
- Autoregressive generation with Temperature, Top-K, and Top-P (Nucleus) sampling
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192          # Vocabulary size (custom BPE corpus)
    max_seq_len: int = 512          # Context window (sequence length T)
    d_model: int = 384              # Embedding dimension (hidden state size d)
    n_layers: int = 6               # Number of Transformer decoder blocks (L)
    n_heads: int = 6                # Number of attention heads (d_k = d_model / n_heads)
    d_ff: int = 1536                # Feed-forward expansion (typically 4 * d_model)
    dropout: float = 0.1            # Dropout probability
    bias: bool = True               # Include bias in Linear and LayerNorm layers
    norm_type: str = "layernorm"    # 'layernorm' or 'rmsnorm'
    tie_word_embeddings: bool = True # Weight tying between token embedding and LM head

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019 / Llama).
    Computationally faster than LayerNorm by dropping mean centering.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS = sqrt(mean(x^2) + eps)
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.
    Projects input to Query, Key, Value representations, enforces autoregressive
    masking so token t cannot attend to t+1 ... T, and computes scaled dot-product attention.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        # Batched projection for Q, K, V -> shape [B, T, 3 * d_model]
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        # Output projection
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        # Dropouts
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Register causal mask as persistent non-trainable buffer
        # Lower-triangular matrix of 1s: shape [1, 1, max_seq_len, max_seq_len]
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer("causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # Batch size, Sequence length, Embedding dimension (d_model)

        # 1. Project and split into Q, K, V
        qkv = self.qkv_proj(x)  # [B, T, 3 * C]
        q, k, v = qkv.chunk(3, dim=-1)  # Each is [B, T, C]

        # 2. Reshape into multi-head format: [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. Scaled Dot-Product Attention: A = (Q @ K^T) / sqrt(d_k)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, n_heads, T, T]

        # 4. Apply lower-triangular causal mask: fill future positions with -inf
        mask_slice = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(mask_slice == 0, float("-inf"))

        # 5. Softmax and Attention Dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 6. Weighted sum over values: Out = Softmax(Scores) @ V
        out = torch.matmul(attn_weights, v)  # [B, n_heads, T, head_dim]

        # 7. Concatenate heads back to [B, T, C] and project
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return out


class MLP(nn.Module):
    """
    Position-wise Feed-Forward Network.
    Expands hidden dimension to d_ff (usually 4 * d_model), applies GELU, and projects back.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model] -> [B, T, d_ff] -> [B, T, d_model]
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """
    Transformer Decoder Block with Pre-Layer Normalization architecture.
    Pre-LN provides superior gradient propagation and training stability over Post-LN.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.norm_type == "rmsnorm":
            self.ln1 = RMSNorm(config.d_model)
            self.ln2 = RMSNorm(config.d_model)
        else:
            self.ln1 = nn.LayerNorm(config.d_model, elementwise_affine=config.bias)
            self.ln2 = nn.LayerNorm(config.d_model, elementwise_affine=config.bias)

        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN: Residual connection over normalized attention & MLP
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """
    Autoregressive Decoder-Only Transformer (GPT).
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # 1. Embeddings: Token embeddings + Learned positional embeddings
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embeddings = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        # 2. Stack of Transformer Decoder Blocks
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])

        # 3. Final LayerNorm before language modeling head
        if config.norm_type == "rmsnorm":
            self.ln_f = RMSNorm(config.d_model)
        else:
            self.ln_f = nn.LayerNorm(config.d_model, elementwise_affine=config.bias)

        # 4. Language Modeling Head: projects hidden state -> vocabulary logits
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Optional Weight Tying (Press & Wolf, 2017)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # Weight initialization following GPT-2 standard
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for training and inference.
        idx: Tensor of token indices [B, T]
        targets: Optional ground truth next tokens [B, T]
        Returns:
            logits: [B, T, vocab_size]
            loss: scalar cross-entropy loss if targets provided, else None
        """
        B, T = idx.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds context window {self.config.max_seq_len}"
        )

        # Token + Positional embeddings
        device = idx.device
        pos = torch.arange(0, T, dtype=torch.long, device=device)  # [T]
        tok_emb = self.tok_embeddings(idx)                         # [B, T, d_model]
        pos_emb = self.pos_embeddings(pos)                         # [T, d_model]
        x = self.drop(tok_emb + pos_emb)                           # [B, T, d_model]

        # Pass through decoder stack
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.ln_f(x)                                           # [B, T, d_model]

        # Compute vocabulary logits
        logits = self.lm_head(x)                                   # [B, T, vocab_size]

        loss = None
        if targets is not None:
            # Flatten B and T to compute cross entropy loss
            # Shift alignment: logits[:, t, :] predicts targets[:, t]
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Calculate total trainable parameters."""
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding and not self.config.tie_word_embeddings:
            n_params -= self.pos_embeddings.weight.numel()
        return n_params

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.0,
        eos_id: Optional[int] = None
    ) -> torch.Tensor:
        """
        Autoregressive generation supporting Temperature, Top-K, and Nucleus (Top-P) sampling.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context if sequence exceeds max_seq_len
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len:]

            # Forward pass: extract logits at the last time step
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # [B, vocab_size]

            # Repetition Penalty
            if repetition_penalty != 1.0:
                for b in range(idx.shape[0]):
                    used_tokens = set(idx[b].tolist())
                    for token in used_tokens:
                        if logits[b, token] < 0:
                            logits[b, token] *= repetition_penalty
                        else:
                            logits[b, token] /= repetition_penalty

            # Temperature Scaling
            if temperature > 0.0:
                logits = logits / temperature
            else:
                # Greedy decoding (argmax)
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
                idx = torch.cat((idx, next_token), dim=1)
                if eos_id is not None and (next_token == eos_id).all():
                    break
                continue

            # Top-K Filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-P (Nucleus) Filtering
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above top_p threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift right by 1 to keep the first token above threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                # Scatter mask back to original indices
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")

            # Sample from categorical distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to generated sequence
            idx = torch.cat((idx, next_token), dim=1)

            if eos_id is not None and (next_token == eos_id).all():
                break

        return idx
