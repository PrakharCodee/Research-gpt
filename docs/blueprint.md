# ResearchGPT: Domain-Specialised GPT Model & Evidence-Grounded Research Assistant
## Comprehensive Architectural Blueprint & Postgraduate Dissertation Specification

---

## 1. Problem Definition and Research Questions

### 1.1 Target Users, Use Cases, and Scope Boundaries
* **Target Users:** Academic researchers, graduate students, machine-learning engineers, and technical evaluators who read dense technical literature.
* **Core Use Cases:**
  1. *Verifiable Answering:* Answering domain-specific questions where every empirical statement links directly to specific document passages with section, page, and chunk metadata.
  2. *Cross-Document Synthesis & Contrast:* Comparing contradictory findings, benchmarks, or methodologies across multiple papers (e.g., comparing inference latencies of speculative decoding vs. KV cache quantization).
  3. *Honest Abstention:* Formally identifying when an answer is unsupported by the provided document collection and declaring "Insufficient Evidence" rather than confabulating.
* **Scope Boundaries (What the project is NOT):**
  * It is *not* a generic chatbot or wrapper around a closed API.
  * It does *not* claim that Track A (a small scratch model) will out-generate 7B+ open-weight models. Track A's role is architectural transparency and mechanistic study; Track B is the applied assistant.

### 1.2 Manageable Technical Domain: "Efficient Deep Learning & LLM Systems"
* **Domain Rationale:** High density of empirical results, mathematical formulas, and benchmarks. arXiv provides open-access papers under CC-BY and arXiv non-exclusive distribution licenses.
* **Target Corpus:** 1,000–3,000 recent papers (2020–2026) focusing on quantization (AWQ, GPTQ, SmoothQuant), pruning, FlashAttention, KV cache compression, and speculative decoding.

### 1.3 Testable Research Questions (RQs)
* **RQ1 (Representation & Architecture - Track A):** *How does the choice of positional encoding scheme (Rotary Position Embeddings vs. Learned Absolute Embeddings) and normalization placement (Pre-LayerNorm vs. RMSNorm) impact training stability, sample efficiency, and context length extrapolation in small-scale decoder-only language models?*
* **RQ2 (Adaptation vs. Retrieval - Track B):** *Does parameter-efficient fine-tuning (QLoRA) on domain-specific question-passage pairs yield statistically significant improvements in citation fidelity and hallucination reduction compared to retrieval augmentation on an unadapted open-weight instruction baseline?*
* **RQ3 (Abstention & Groundedness Calibration):** *Can a hybrid verification gate (combining dense retrieval relevance scores with Natural Language Inference entailment) reliably trigger abstention on unanswerable and out-of-corpus queries with a false-positive hallucination rate below 5%?*

### 1.4 Essential Contributions vs. Optional Stretch Goals

| Track | Essential Contributions (Core Scope) | Optional Stretch Goals |
| :--- | :--- | :--- |
| **Track A (Scratch GPT)** | Custom configurable PyTorch decoder-only Transformer; Custom BPE tokenizer trained on corpus; Pre-LN vs. Post-LN/RMSNorm ablation; Full training loop with mixed precision and gradient accumulation; Checkpoint/resume engine; Generation sampler (top-k, top-p, temperature). | FlashAttention-2 integration via CUDA kernels; Rotary Positional Embeddings (RoPE) extrapolation test; Small-scale instruction tuning on synthetic prompts. |
| **Track B (Applied Assistant)** | Hierarchical PDF parser extracting section hierarchy and metadata; Hybrid retrieval (Dense BM25 + BGE embeddings); Strict citation tag generation `[DocID, p.X, §Y]`; Abstention fallback on low confidence; QLoRA fine-tuning on domain QA; Streamlit/FastAPI user interface. | Cross-encoder reranker integration; Graph-RAG over citation networks; Hallucination guardrail with automated NLI DeBERTa verification in real-time streaming. |

---

## 2. System Architecture & Dual-Track Separation

```mermaid
flowchart TD
    subgraph DataEngine["1. Corpus & Ingestion Pipeline"]
        A[arXiv API / Open Access PDFs] --> B[PDF Extractor: PyMuPDF / Section Parser]
        B --> C[Clean & Deduplicate: MinHash LSH]
        C --> D[Domain Corpus: Train/Val/Test Doc Splits]
    end

    subgraph TrackA["2. Track A: GPT from Scratch"]
        D --> E[Custom BPE Tokenizer Training]
        E --> F[PyTorch Decoder-Only Transformer]
        F --> G[Pretraining Loop: AdamW, Cosine, AMP]
        G --> H[Evaluation: Loss, PPL, Attention Visualisation]
    end

    subgraph TrackB["3. Track B: Applied Grounded Assistant"]
        D --> I[Hierarchical Chunking & Embedding: BGE-small]
        I --> J[Vector Store: FAISS / Qdrant + BM25 Hybrid]
        D --> K[Domain Instruction Dataset Generation]
        K --> L[Open-Weight Base: Qwen2.5-3B / Llama-3.2-3B]
        L --> M[QLoRA / LoRA Parameter-Efficient Adaptation]
        J & M --> N[Evidence-Grounded Generator & Citation Engine]
        N --> O[Abstention & NLI Hallucination Verification Gate]
    end

    subgraph Serving["4. Serving & Interface"]
        O --> P[FastAPI Backend: Streaming SSE]
        P --> Q[Streamlit / React Research Assistant UI]
    end
```

---
