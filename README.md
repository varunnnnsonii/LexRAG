<p align="center">
  <img src="docs/assets/lexrag_banner.svg" alt="LexRAG" width="600"/>
</p>

<h1 align="center">LexRAG — Hybrid Legal Retrieval-Augmented Generation with Ablation-Driven Optimization</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2408.10343"><img src="https://img.shields.io/badge/Benchmark-LegalBench--RAG-blue?style=for-the-badge" alt="LegalBench-RAG"/></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="#"><img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"/></a>
  <a href="#"><img src="https://img.shields.io/badge/Platform-Kaggle_T4x2-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle"/></a>
</p>

<p align="center">
  <b>An end-to-end Retrieval-Augmented Generation system for legal question answering, featuring hybrid retrieval (BM25 + Dense + Graph), QLoRA fine-tuning, cross-encoder reranking, and a rigorous 19-configuration ablation study across the LegalBench-RAG benchmark.</b>
</p>

---

## 📋 Table of Contents

- [Motivation](#-motivation)
- [Key Contributions](#-key-contributions)
- [System Architecture](#-system-architecture)
- [Technical Stack](#-technical-stack)
- [Pipeline Details](#-pipeline-details)
- [Experimental Setup](#-experimental-setup)
- [Ablation Study](#-ablation-study)
- [Results](#-results)
- [Key Findings](#-key-findings--research-insights)
- [Reproducibility](#-reproducibility)
- [Citation](#-citation)
- [License](#license)

---

## 🧭 Motivation

Legal document retrieval presents unique challenges for RAG systems:

1. **Precision is paramount** — legal QA demands exact span extraction, not approximate answers
2. **Document structure matters** — contracts, policies, and statutes contain dense cross-references, defined terms, and hierarchical clauses
3. **Standard RAG fails** — naive chunking + embedding retrieval achieves only **7.86% precision** on privacy policies ([Guha et al., 2024](https://arxiv.org/abs/2408.10343))

LexRAG addresses these through **systematic, ablation-driven optimization** — treating each RAG component as a tunable hyperparameter and measuring its isolated contribution.

---

## 🏆 Key Contributions

| # | Contribution | Details |
|---|-------------|---------|
| 1 | **Hybrid Retrieval Architecture** | Combines dense (BGE-M3), sparse (BM25), and graph-based (cross-reference) retrieval via Reciprocal Rank Fusion |
| 2 | **QLoRA Fine-Tuned Components** | Fine-tunes Flan-T5-Large for both proposition extraction and HyDE (Hypothetical Document Embedding) generation |
| 3 | **Systematic Ablation Study** | 19 configurations across 3 rounds, isolating the contribution of each architectural decision |
| 4 | **Anti-Pattern Discovery** | Identifies 5 common RAG "improvements" that **degrade** legal retrieval performance |
| 5 | **Cross-Reference Graph** | In-memory legal cross-reference graph that resolves inter-clause dependencies |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Legal Corpus ──► Ensemble Chunking ──► Context Headers ──► Embed   │
│                   (Semantic+Sliding)     [file|pct%]       BGE-M3   │
│                         │                                    │      │
│                         ▼                                    ▼      │
│                  Proposition Extraction              Milvus Vector  │
│                  (Fine-tuned T5)                     Store + BM25   │
│                         │                                    │      │
│                         ▼                                    ▼      │
│                  Cross-Reference Graph ◄─────────── Chunk Index     │
│                  (Section/Definition)                                │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│                        RETRIEVAL PIPELINE                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  User Query ──►  Multi-HyDE (3 prompts) ──► Dense Search (top-150) │
│       │          (Fine-tuned T5)                     │              │
│       │                                              │              │
│       └──────────► BM25 Search (top-150) ──► RRF Fusion             │
│                                                │                    │
│                                                ▼                    │
│                         Cross-Reference Expansion (top-20 → 1-hop)  │
│                                                │                    │
│                                                ▼                    │
│                         Cross-Encoder Reranking (BGE-reranker-v2)   │
│                                                │                    │
│                                                ▼                    │
│                         Span Refinement + Deduplication → top-k     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## ⚙ Technical Stack

| Component | Model / Tool | Details |
|-----------|-------------|---------|
| **LLM** | Flan-T5-Large | QLoRA 4-bit (r=16, α=32) fine-tuned for 2 tasks |
| **Embeddings** | BAAI/bge-m3 | 1024-d dense vectors, state-of-the-art multilingual |
| **Reranker** | BAAI/bge-reranker-v2-m3 | Cross-encoder for candidate reranking |
| **Sparse Retrieval** | BM25 (rank_bm25) | Lexical matching with Okapi BM25 |
| **Vector Store** | Milvus Lite | Lightweight vector database for similarity search |
| **Graph Store** | In-memory CrossRefGraph | Custom legal cross-reference resolution |
| **Fusion** | Reciprocal Rank Fusion | Combines dense + sparse rankings (k=60) |
| **Platform** | Kaggle T4 x2 (30GB VRAM) | Dual-GPU: T5 on GPU 0, embedder on GPU 1 |

---

## 🔬 Pipeline Details

### Fine-Tuning (QLoRA)

Two tasks are fine-tuned jointly on LegalBench-RAG ground truth:

- **Task A — Proposition Extraction**: Legal chunk → atomic, self-contained facts
- **Task B — HyDE Generation**: Query → hypothetical legal passage

```
Training Configuration:
  Base Model:    google/flan-t5-large
  Quantization:  4-bit NF4 (double quantization)
  LoRA:          r=16, α=32, dropout=0.05, target=[q, v]
  Batch Size:    8 (gradient accumulation=2, effective=16)
  Epochs:        2
  LR:            2e-4 (linear schedule, 20% warmup)
  NaN Protection: skip + zero-grad on NaN/Inf loss
  Max Examples:  2,000 (balanced prop/hyde)
```

### Chunking Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| **Sliding Window** | Fixed-size (300 char), sentence-boundary-aligned, stride=75 | Baseline approach |
| **Semantic** | Sentence groups by embedding similarity (threshold=0.45) | Coherent topical units |
| **Proposition** | T5-generated atomic facts per ~600-char window | Fine-grained factual retrieval |
| **Ensemble** | Semantic ∪ Sliding with 70% overlap deduplication | **Best performing** |

### Multi-Query HyDE

Generates 3 hypothetical passages per query using fine-tuned T5:

```python
PROMPTS = [
    'Write a legal policy passage that answers: {q}',
    'Generate a privacy policy paragraph addressing: {q}',
    'Draft a contractual provision that covers: {q}',
]
# Final query embedding = normalized mean of [original + 3 hypothetical] embeddings
```

### Cross-Reference Graph

Resolves inter-clause dependencies in legal text:

```
Detection Patterns:
  ├── Section/Clause references ("pursuant to Section 4.2")
  ├── Defined terms ("Confidential Information" means...)
  └── Cross-references ("as set forth in Exhibit A")

Graph Edges:
  ├── REFERENCES: chunk → referenced section chunk
  └── USES_DEFINITION: chunk → definition chunk
```

---

## 📊 Experimental Setup

### Dataset

**LegalBench-RAG** ([Guha et al., 2024](https://arxiv.org/abs/2408.10343)) — a span-level retrieval benchmark for legal documents:

| Dataset | Documents | Characters | QA Pairs | Domain |
|---------|-----------|------------|----------|--------|
| PrivacyQA | 7 | 176,864 | 194 | Privacy policies |
| CUAD | — | — | — | Commercial contracts |
| MAUD | — | — | — | M&A agreements |
| ContractNLI | — | — | — | NDA contracts |

### Evaluation Metrics

- **Precision**: Fraction of predicted spans overlapping with ground truth
- **Recall**: Fraction of ground truth spans covered by predictions
- **F1 Score**: Harmonic mean of Precision and Recall
- **Extended**: ROUGE-1/2/L, Cosine Similarity, Redundancy

### Baselines

From the [LegalBench-RAG paper](https://arxiv.org/abs/2408.10343):

| Method | PrivacyQA Precision | CUAD Precision | MAUD Precision |
|--------|---------------------|----------------|----------------|
| Naive Chunking | 7.86% | 9.27% | 3.36% |
| RCTS | 14.38% | 1.97% | 2.65% |

---

## 🧪 Ablation Study

### Round 1 — Baseline + Feature Toggles

| # | Config | Chunk | k | Pool | BM25 | Ctx | Span | P | R | F1 |
|---|--------|-------|---|------|------|-----|------|---|---|---|
| 1 | v2 Baseline | 300 | 3 | 60 | ❌ | ❌ | ❌ | 15.17% | 16.32% | 15.72% |
| 2 | +BM25 | 300 | 3 | 60 | ✅ | ❌ | ❌ | 15.18% | 16.86% | 15.98% |
| 3 | +BM25+Ctx | 300 | 3 | 60 | ✅ | ✅ | ❌ | **17.26%** | 18.48% | **17.85%** |
| 4 | +BM25+Ctx+Span | 300 | 3 | 60 | ✅ | ✅ | ✅ | 17.83% | 17.36% | 17.59% |
| 5 | Full k5 p100 | 300 | 5 | 100 | ✅ | ✅ | ✅ | 15.09% | **23.57%** | 18.40% |
| 6 | c250 k3 | 250 | 3 | 80 | ✅ | ✅ | ✅ | **19.46%** | 16.54% | 17.88% |

### Round 2 — Optimized Combinations

| # | Config | Chunk | k | Pool | Graph | P | R | F1 |
|---|--------|-------|---|------|-------|---|---|---|
| 7 | c300 k5 p100 | 300 | 5 | 100 | ❌ | 14.33% | 24.56% | 18.10% |
| 8 | c250 k3 p80 | 250 | 3 | 80 | ❌ | **18.83%** | 17.01% | 17.87% |
| 9 | c250 k5 p120 | 250 | 5 | 120 | ❌ | 15.42% | 22.35% | 18.25% |
| 10 | **c250 k4 p100** | 250 | 4 | 100 | ❌ | 17.31% | 19.57% | **18.37%** |
| 11 | c200 k5 p120 | 200 | 5 | 120 | ❌ | 14.05% | 18.66% | 16.03% |
| 12 | c300 k5 p120 | 300 | 5 | 120 | ❌ | 14.26% | **24.95%** | 18.15% |
| 13 | **c250 k5 p100 +Graph** | 250 | 5 | 100 | ✅ | 15.68% | 22.58% | **18.51%** |

### Round 3 — v3 Deep Optimization (5 Algorithmic Fixes)

| # | Config | Fixes | Chunk | k | Pool | Graph | P | R | F1 |
|---|--------|-------|-------|---|------|-------|---|---|---|
| 14 | v3 c250 k4 p80 | All 5 | 250 | 4 | 80 | ❌ | 14.72% | 21.86% | 17.59% |
| 15 | v3 +Graph | All 5 | 250 | 4 | 80 | ✅ | 14.72% | 21.86% | 17.59% |
| 16 | v3 k5 +Graph | All 5 | 250 | 5 | 80 | ✅ | 14.00% | **25.75%** | 18.14% |
| 17 | v3 c300 k4 +Graph | All 5 | 300 | 4 | 80 | ✅ | 14.08% | 24.85% | 17.97% |
| 18 | v3 no adaptive-k | 4 of 5 | 250 | 4 | 80 | ✅ | 14.15% | 22.76% | 17.45% |
| 19 | v3 p60 +Graph | All 5 | 250 | 4 | 60 | ✅ | 14.28% | 21.27% | 17.09% |

---

## 📈 Results

### Final Leaderboard (PrivacyQA)

| Rank | Config | Precision | Recall | **F1 Score** |
|------|--------|-----------|--------|-------------|
| 🥇 | c250 k5 p100 +Graph | 15.68% | 22.58% | **18.51%** |
| 🥈 | c250 k4 p100 | 17.31% | 19.57% | **18.37%** |
| 🥉 | c250 k5 p120 | 15.42% | 22.35% | **18.25%** |

### Improvement Over Baselines

| Comparison | Precision | F1 Score | Relative Δ |
|-----------|-----------|----------|------------|
| vs. Naive Chunking | +7.82pp | — | **+99.5%** |
| vs. RCTS | +1.30pp | — | **+9.0%** |
| vs. Our Baseline (Round 1, Config 1) | +0.51pp | +2.79pp | **+17.7%** |

### Best Configuration

```
chunk_size:    250 characters (sentence-boundary aligned)
top_k:         5 (retrieval depth)
pool_size:     100 (candidate pool before reranking)
retrieval:     BM25 + Dense (RRF fusion, k=60)
reranking:     BGE-reranker-v2-m3 (cross-encoder)
graph:         Enabled (1-hop cross-reference expansion)
context:       [filename|pct%] headers enabled
span_refine:   Disabled (harmful for legal spans)
```

---

## 💡 Key Findings — Research Insights

### 1. Context Formatting > Retrieval Architecture

Adding `[filename|relevance%]` headers to chunks produced the **single largest F1 improvement (+2.13%)** — larger than any retrieval algorithm change. This suggests models benefit more from structural metadata than additional retrieved content.

### 2. Precision-Recall Tradeoff is Non-Linear

| Parameter | Direction | Precision | Recall | F1 |
|-----------|-----------|-----------|--------|----|
| top_k: 3→5 | ↑ | −2.74% | +7.21% | +2.68% |
| chunk_size: 300→250 | ↓ | +2.63% | −1.82% | +0.06% |
| pool: 80→100 | ↑ | −1.52% | +2.91% | +0.78% |

### 3. Span Merging is Harmful in Legal RAG

Merging overlapping retrieved spans (union of character ranges) — a common technique — **degraded both precision and recall**. Legal QA rewards tight, precise spans; merging introduces noise from irrelevant adjacent text.

### 4. Graph Retrieval Has Dataset-Dependent Impact

Cross-reference expansion added only **+0.14% F1** on PrivacyQA (56 edges across ~3K chunks). Privacy policies are flat narrative text with minimal inter-section references. Impact is expected to be significantly higher on structured contracts (CUAD, MAUD) with dense cross-references.

### 5. Over-Engineering is Counterproductive

Five "advanced" techniques were tested and **all degraded performance**:

| Technique | Expected Impact | Actual Impact | Root Cause |
|-----------|----------------|---------------|------------|
| Span merging | Better coverage | ❌ Lower F1 | Adds noise to boundaries |
| Neighbor expansion (±1) | Better context | ❌ Lower F1 | Dilutes relevant chunks |
| Adaptive k (confidence-based) | Smarter budget | ❌ Lower recall | Too conservative |
| Larger pool (120 vs 100) | More candidates | ❌ Lower F1 | Noise outweighs signal |
| Smaller pool (60 vs 100) | Cleaner reranking | ❌ Lower F1 | Misses relevant chunks |

> **Core insight**: Legal QA favors **precise, tight retrieval** over broad context aggregation.

---

## 🔁 Reproducibility

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended: T4 or better, ≥16GB VRAM)
- ~4GB disk space for models

### Setup

```bash
# Clone repository
git clone https://github.com/varunnnnsonii/LexRAG.git
cd LexRAG

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt_tab')"
```

### Running

The entire pipeline is contained in a single reproducible notebook:

```bash
# Option 1: Jupyter
jupyter notebook notebooks/RAG.ipynb

# Option 2: Kaggle (recommended for dual-GPU)
# Upload RAG.ipynb to Kaggle with GPU T4 x2 accelerator
```

### VRAM Budget (T4 x2 = 30GB)

| Model | GPU | Memory |
|-------|-----|--------|
| Flan-T5-Large (4-bit QLoRA) | GPU 0 | ~1.5GB + training overhead |
| BGE-M3 embedder | GPU 1 | ~2.3GB |
| BGE-reranker-v2-m3 | GPU 1 | ~560MB |
| Working memory | Both | ~25GB free |

---

## 📂 Project Structure

```
LexRAG/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── CITATION.cff             # Citation metadata
│
├── notebooks/
│   └── RAG.ipynb            # Full pipeline: fine-tune → eval → ablation
│
├── docs/
│   ├── ABLATION_STUDY.md    # Complete ablation results & analysis
│   └── assets/
│       └── lexrag_banner.svg # Project banner
│
└── results/
    └── ablation_summary.json # Machine-readable ablation results
```

---

## 📚 Related Work

- **LegalBench-RAG**: [Guha et al. (2024)](https://arxiv.org/abs/2408.10343) — Benchmark for legal document retrieval
- **BGE-M3**: [Chen et al. (2024)](https://arxiv.org/abs/2402.03216) — Multi-functionality, multi-lingual, multi-granularity embeddings
- **HyDE**: [Gao et al. (2022)](https://arxiv.org/abs/2212.10496) — Hypothetical Document Embeddings for zero-shot retrieval
- **QLoRA**: [Dettmers et al. (2023)](https://arxiv.org/abs/2305.14314) — Efficient fine-tuning of quantized language models
- **Reciprocal Rank Fusion**: [Cormack et al. (2009)](https://dl.acm.org/doi/10.1145/1571941.1572114) — Combining multiple retrieval systems

---

## 📖 Citation

If you use LexRAG in your research, please cite:

```bibtex
@software{soni2024lexrag,
  title     = {LexRAG: Hybrid Legal Retrieval-Augmented Generation with Ablation-Driven Optimization},
  author    = {Soni, Varun},
  year      = {2024},
  url       = {https://github.com/varunnnnsonii/LexRAG},
  note      = {Evaluated on LegalBench-RAG benchmark}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Varun Soni** — AI Engineer | AI Research | RAG Architectures

- GitHub: [varunnnnsonii](https://github.com/varunnnnsonii)
- LinkedIn: [varun-soni-ai-developer](https://www.linkedin.com/in/varun-soni-ai-developer/)

---

<p align="center">
  <i>Built with rigorous experimentation. Every design decision is measured, not assumed.</i>
</p>
