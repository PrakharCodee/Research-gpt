"""
Unit Tests for Track A: Decoder-Only GPT Transformer
===================================================
Run with: python -m pytest test_track_a.py or python test_track_a.py
"""

import math
import torch
import torch.nn as nn
from track_a_model import GPT, GPTConfig


def test_causal_mask_gradient_leak():
    """
    RIGOROUS CAUSAL ATTENTION LEAK TEST:
    Ensures token at position t cannot attend to or receive gradient from t+k (future tokens).
    If a future token's input is modified, earlier token predictions MUST NOT change.
    """
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=100,
        max_seq_len=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0
    )
    model = GPT(config)
    model.eval()

    # Create sequence of length 8
    seq_len = 8
    x = torch.randint(0, config.vocab_size, (1, seq_len))

    # Obtain baseline logits
    with torch.no_grad():
        logits_orig, _ = model(x)

    # Now alter the LAST token (position 7)
    x_altered = x.clone()
    x_altered[0, -1] = (x_altered[0, -1] + 1) % config.vocab_size

    with torch.no_grad():
        logits_altered, _ = model(x_altered)

    # Check: positions 0 to 6 MUST BE IDENTICAL within float precision!
    diff_prefix = torch.max(torch.abs(logits_orig[0, :-1, :] - logits_altered[0, :-1, :])).item()
    assert diff_prefix < 1e-5, f"Causal attention leakage detected! Difference: {diff_prefix}"

    # Check: position 7 (last token) SHOULD be different
    diff_last = torch.max(torch.abs(logits_orig[0, -1, :] - logits_altered[0, -1, :])).item()
    assert diff_last > 1e-4, "Altered token produced identical output (unexpected)"
    print("[PASS] Causal Mask Gradient Leak Test passed successfully.")


def test_tensor_dimensions_and_shapes():
    """Verifies that all internal layer dimensions and output shapes match expectations."""
    B, T = 4, 32
    config = GPTConfig(
        vocab_size=256,
        max_seq_len=64,
        d_model=128,
        n_layers=3,
        n_heads=4,
        d_ff=512
    )
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (B, T))
    logits, _ = model(x)

    assert logits.shape == (B, T, config.vocab_size), (
        f"Expected shape ({B}, {T}, {config.vocab_size}), got {logits.shape}"
    )
    print(f"[PASS] Tensor Dimensions Test: Output shape {logits.shape} verified.")


def test_loss_computation_and_backward():
    """Verifies cross-entropy loss computation, ignore_index, and backward pass."""
    B, T = 2, 16
    config = GPTConfig(vocab_size=128, max_seq_len=32, d_model=64, n_layers=2, n_heads=2)
    model = GPT(config)
    model.train()

    x = torch.randint(0, config.vocab_size, (B, T))
    y = torch.randint(0, config.vocab_size, (B, T))

    # Set some targets to -1 (should be ignored in loss)
    y[0, :3] = -1

    logits, loss = model(x, targets=y)
    assert loss is not None and not torch.isnan(loss) and not torch.isinf(loss)
    assert loss.item() > 0.0

    # Test backward pass
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient detected in {name}"

    print(f"[PASS] Loss Computation & Backward Test: Loss = {loss.item():.4f}, Gradients healthy.")


def test_deterministic_greedy_generation():
    """Verifies that greedy decoding (temperature=0) produces deterministic outputs."""
    config = GPTConfig(vocab_size=64, max_seq_len=32, d_model=64, n_layers=2, n_heads=2)
    model = GPT(config)
    model.eval()

    prompt = torch.tensor([[5, 12, 19, 2]], dtype=torch.long)
    gen1 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    gen2 = model.generate(prompt, max_new_tokens=10, temperature=0.0)

    assert torch.equal(gen1, gen2), "Greedy generation is not deterministic!"
    assert gen1.shape == (1, 14), f"Expected generated length 14, got {gen1.shape[1]}"
    print("[PASS] Deterministic Greedy Generation Test passed.")


def test_rmsnorm_option():
    """Verifies that RMSNorm config runs cleanly as an ablation alternative to LayerNorm."""
    config = GPTConfig(
        vocab_size=128, max_seq_len=32, d_model=64, n_layers=2, n_heads=2, norm_type="rmsnorm"
    )
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (2, 8))
    logits, _ = model(x)
    assert logits.shape == (2, 8, 128)
    print("[PASS] RMSNorm Alternative Normalization Test passed.")


if __name__ == "__main__":
    print("=" * 60)
    print("Running ResearchGPT Track A Unit Tests...")
    print("=" * 60)
    test_causal_mask_gradient_leak()
    test_tensor_dimensions_and_shapes()
    test_loss_computation_and_backward()
    test_deterministic_greedy_generation()
    test_rmsnorm_option()
    print("=" * 60)
    print("ALL UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
