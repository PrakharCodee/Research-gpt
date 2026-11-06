"""
ResearchGPT - Track A: Reproducible Pretraining Loop
===================================================
Author: Senior LLM Engineer & Researcher
Features:
- AdamW with decoupled weight decay (excluding 1D biases and layernorm weights)
- Cosine annealing learning rate schedule with linear warmup
- Automatic Mixed Precision (AMP) with torch.cuda.amp.GradScaler
- Gradient Accumulation for larger effective batch sizes
- Gradient Norm Clipping to prevent exploding gradients
- Comprehensive checkpointing and resume support
- Validation loss and perplexity evaluation
"""

import os
import math
import time
from typing import Tuple, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from track_a_model import GPT, GPTConfig


class SyntheticTextDataset(Dataset):
    """
    Demonstration and benchmark dataset yielding tokenized context sequences.
    In production, replace with binary memory-mapped numpy array of tokens.
    """
    def __init__(self, num_samples: int, seq_len: int, vocab_size: int):
        self.seq_len = seq_len
        # Generate synthetic sequences with consistent patterns for test runs
        torch.manual_seed(1337)
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len + 1))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.data[idx]
        x = seq[:-1]  # Input: tokens 0 to T-1
        y = seq[1:]   # Target: tokens 1 to T (next token prediction)
        return x, y


def configure_optimizers(model: GPT, lr: float, weight_decay: float, betas: Tuple[float, float]) -> torch.optim.Optimizer:
    """
    Decoupled Weight Decay:
    Applies weight decay ONLY to 2D weight tensors (linear layers, embeddings).
    Biases and 1D normalization weights (LayerNorm/RMSNorm scale and bias) are NOT decayed.
    """
    decay_params = []
    nodecay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas, eps=1e-8)
    return optimizer


def get_lr_cosine_schedule(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float
) -> float:
    """
    Computes learning rate with linear warmup followed by cosine annealing decay.
    """
    if step < warmup_steps:
        # Linear warmup
        return max_lr * (step + 1) / (warmup_steps + 1)
    if step > max_steps:
        return min_lr
    # Cosine decay down to min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    cosine_coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss_and_perplexity(
    model: GPT,
    dataloader: DataLoader,
    device: torch.device,
    eval_iters: int = 20
) -> Tuple[float, float]:
    """
    Evaluates cross-entropy loss and Perplexity (PPL = exp(loss)).
    Note on Perplexity Comparison:
    Cross-entropy is measured in nats per token. Perplexity = exp(Loss).
    IMPORTANT: You CANNOT compare perplexity across models with different tokenizers!
    A larger vocabulary splits text into fewer, longer tokens, naturally changing the per-token loss.
    To compare models with different tokenizers, one must normalize by character count or byte count:
    Bits-Per-Byte (BPB) = (Loss * num_tokens) / (num_bytes * ln(2)).
    """
    model.eval()
    total_loss = 0.0
    count = 0

    for i, (x, y) in enumerate(dataloader):
        if i >= eval_iters:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        total_loss += loss.item()
        count += 1

    mean_loss = total_loss / max(count, 1)
    perplexity = math.exp(min(mean_loss, 20.0))  # Cap to prevent overflow
    model.train()
    return mean_loss, perplexity


def train_scratch_gpt(
    config: GPTConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_steps: int = 100,
    warmup_steps: int = 20,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    weight_decay: float = 0.1,
    gradient_accumulation_steps: int = 4,
    clip_grad_norm: float = 1.0,
    checkpoint_dir: str = "./checkpoints",
    resume_from: str = None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training] Using compute device: {device}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Initialize model
    model = GPT(config).to(device)
    print(f"[Architecture] Trainable parameters: {model.get_num_params() / 1e6:.2f} Million")

    # Optimizer
    optimizer = configure_optimizers(model, lr=max_lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    # Mixed precision scaler (FP16 or BF16)
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_step = 0
    best_val_loss = float("inf")

    # Checkpoint resume support
    if resume_from and os.path.exists(resume_from):
        print(f"[Checkpoint] Resuming training from {resume_from}...")
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))

    model.train()
    optimizer.zero_grad(set_to_none=True)

    train_iter = iter(train_loader)
    t0 = time.time()

    print("[Training] Starting optimization loop...")
    for step in range(start_step, max_steps):
        # Update learning rate according to cosine schedule
        lr = get_lr_cosine_schedule(step, warmup_steps, max_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        accumulated_loss = 0.0

        # Gradient Accumulation Loop
        for micro_step in range(gradient_accumulation_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _, loss = model(x, targets=y)
                # Scale loss by accumulation steps
                loss = loss / gradient_accumulation_steps

            accumulated_loss += loss.item()
            scaler.scale(loss).backward()

        # Gradient norm clipping
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

        # Step optimizer and update scaler
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # Periodic logging and evaluation
        if step % 20 == 0 or step == max_steps - 1:
            t1 = time.time()
            dt = t1 - t0
            val_loss, val_ppl = estimate_loss_and_perplexity(model, val_loader, device, eval_iters=10)
            print(
                f"Step {step:4d}/{max_steps:4d} | "
                f"Train Loss: {accumulated_loss * gradient_accumulation_steps:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"LR: {lr:.2e} | "
                f"Grad Norm: {grad_norm:.2f} | "
                f"Time: {dt:.1f}s"
            )
            t0 = time.time()

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "best_val_loss": best_val_loss
                }, ckpt_path)
                print(f" -> Checkpoint saved to {ckpt_path}")

    print("[Training] Complete!")
    return model


if __name__ == "__main__":
    # Rapid verification smoke-run
    smoke_config = GPTConfig(
        vocab_size=256,
        max_seq_len=64,
        d_model=128,
        n_layers=3,
        n_heads=4,
        d_ff=256
    )
    train_ds = SyntheticTextDataset(num_samples=128, seq_len=64, vocab_size=256)
    val_ds = SyntheticTextDataset(num_samples=32, seq_len=64, vocab_size=256)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(base_dir, "scratch_checkpoints")
    train_scratch_gpt(
        smoke_config,
        train_loader,
        val_loader,
        max_steps=25,
        warmup_steps=5,
        checkpoint_dir=checkpoint_dir
    )
