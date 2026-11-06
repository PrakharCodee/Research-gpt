# ResearchGPT

> **A Domain-Specialised GPT Language Model and Evidence-Grounded Research Assistant**  
> *Postgraduate Dissertation & Advanced AI Engineering Implementation*

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900.svg?logo=nvidia)](https://developer.nvidia.com/cuda-zone)

---

## Architecture Overview

ResearchGPT is structured into two complementary tracks designed to demonstrate both low-level Transformer architectural mastery and state-of-the-art applied LLM engineering:

```mermaid
flowchart TD
    subgraph TrackA["Track A: GPT from Scratch"]
        A1[Custom BPE Tokenizer] --> A2[Configurable PyTorch GPT]
        A2 --> A3[Pretraining Loop: AMP + Cosine LR]
        A3 --> A4[Ablations: Pre-LN vs RMSNorm]
    end

    subgraph TrackB["Track B: Evidence-Grounded RAG"]
        B1[arXiv Ingestion Pipeline] --> B2[Hybrid Index: FAISS + BM25]
        B2 --> B3[Reciprocal Rank Fusion]
        B3 --> B4[QLoRA Adapted 3B Generator]
        B4 --> B5[Inline Citation Engine & Abstention Gate]
    end
```

### Track A — Decoder-Only Transformer from Scratch
* **PyTorch Core:** Clean, modular implementation of causal multi-head self-attention, feed-forward layers (GELU/SwiGLU), residual connections, and configurable normalisation (Pre-LayerNorm and RMSNorm).
* **Autoregressive Sampling:** Native support for Temperature, Top-K, and Nucleus (Top-P) sampling with repetition penalties.
* **Pretraining Loop:** Decoupled AdamW weight decay, cosine annealing learning rate schedule with warmup, Automatic Mixed Precision (`torch.amp`), and gradient accumulation.
* **Rigorous Verification:** Unit test suite covering causal mask gradient leak checks, tensor shape invariants, and deterministic greedy decoding.

### Track B — Applied Evidence-Grounded Assistant
* **Provenance & Metadata:** Preserves document titles, section headers, page numbers, and chunk hashes.
* **Hybrid Retrieval:** Reciprocal Rank Fusion (RRF) between dense vector embeddings (`BAAI/bge-small-en-v1.5`) and sparse BM25 keyword matching.
* **Security & Prompt Guardrails:** Context sanitization, XML boundary isolation, and prompt injection defense.
* **Honest Abstention:** Calibrated confidence scoring to explicitly declare `"Insufficient Evidence"` when facts are absent from the ingested corpus.

---

## Repository Structure

```
ResearchGPT/
├── models/
│   └── track_a_model.py      # PyTorch Decoder-Only Transformer & Generation Sampler
├── training/
│   └── track_a_train.py      # Reproducible Pretraining Loop with AMP & Checkpointing
├── rag/
│   └── track_b_rag.py        # Hybrid RRF Retriever, Citation Engine & Security Guardrails
├── tests/
│   ├── test_track_a.py       # Causal Leak & Architectural Unit Tests
│   └── test_track_b.py       # RAG, Guardrails & Abstention Tests
├── docs/
│   └── blueprint.md          # Complete Dissertation Proposal & Architectural Blueprint
├── requirements.txt          # Python Dependencies
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/PrakharCodee/ResearchGPT.git
cd ResearchGPT
pip install -r requirements.txt
```

### 2. Run the Verification Tests

```bash
# Test Track A Architecture & Causal Masking
python -m pytest tests/test_track_a.py

# Test Track B Hybrid Retrieval, Guardrails & Abstention
python -m pytest tests/test_track_b.py
```

### 3. Run Track A Pretraining (Smoke Test)

```bash
python training/track_a_train.py
```

---

## Research Questions & Evaluation Matrix

1. **RQ1 (Track A):** Impact of normalisation (Pre-LN vs. RMSNorm) and positional encodings on gradient flow and sample efficiency.
2. **RQ2 (Track B):** Empirical gain of QLoRA instruction tuning vs. unadapted retrieval baselines on citation precision.
3. **RQ3 (Guardrails):** Groundedness and false-positive hallucination rates of calibrated abstention gates.

---

## License
MIT License.
