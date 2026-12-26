# Transformer Architecture from Scratch

**Read the note:** [Transformer Architecture](https://dj92.github.io/tech-notes/notes/transformer-architecture/)

A GPT-style transformer built from first principles: attention, positional encodings, and model architecture.

**Status:** implemented, with 38 passing tests. No trained-model results are published yet. Local and sparse attention are placeholders.

## 📖 Overview

This project implements the **transformer architecture** from "Attention is All You Need" (Vaswani et al., 2017) with clear, educational code. The focus is on understanding **why** transformers work, not just **how** to use them.

### Key Research Questions

1. **Why does self-attention work?** Attention as soft dictionary lookup
2. **How do positional encodings enable position awareness?** Absolute vs. relative vs. rotary
3. **What makes multi-head attention powerful?** Different heads learning different patterns
4. **How do architectural choices affect performance?** GPT vs BERT vs T5

## 🏗 Architecture Components

### 1. Scaled Dot-Product Attention

**Core Formula:**
```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

**Why it works:**
- **Soft dictionary lookup**: Query finds relevant keys, retrieves corresponding values
- **Scaling by sqrt(d_k)**: Prevents dot products from exploding, maintains gradients
- **Softmax**: Normalizes to probability distribution over positions

**Implementation:** `src/attention/self_attention.py`

```python
from src.attention import ScaledDotProductAttention

attn = ScaledDotProductAttention(dropout=0.1)
output, weights = attn(query, key, value, mask=causal_mask)
```

### 2. Multi-Head Attention

**Why multiple heads?** Each head has its own projections, so heads can attend to different patterns, such as nearby tokens, long-range structure, or syntax.

**Formula:**
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)
```

**Implementation:** `src/attention/self_attention.py`

```python
from src.attention import MultiHeadAttention

mha = MultiHeadAttention(d_model=512, num_heads=8)
output, avg_weights = mha(query, key, value, mask)

# Get per-head attention for visualization
head_weights = mha.get_attention_maps(query, key, value, mask)
```

### 3. Positional Encodings

**Problem:** Self-attention is permutation-invariant (order doesn't matter)
**Solution:** Add positional information to embeddings

**Three Approaches:**

#### A. Sinusoidal (Original Transformer)
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Advantages:**
- No learned parameters
- Can extrapolate to longer sequences
- Different frequencies encode position at different scales

#### B. Learned Positional Embeddings (GPT)
```python
pos_emb = nn.Embedding(max_seq_len, d_model)
```

**Advantages:**
- Can learn task-specific position patterns
- Often works better in practice

**Disadvantages:**
- Fixed maximum sequence length
- Can't generalize beyond trained length

#### C. Rotary Position Embedding (RoPE)
Used in modern models (LLaMA, GPT-NeoX)

**Advantages:**
- Relative position encoding
- Better extrapolation to longer sequences
- Efficient implementation

### 4. Feed-Forward Networks

**Formula:**
```
FFN(x) = GELU(x W_1 + b_1) W_2 + b_2
```

**Typical dimensions:**
- d_model → 4 * d_model → d_model
- Example: 512 → 2048 → 512

**Why GELU over ReLU?**
- Smoother gradients
- Better empirical performance
- Stochastic regularization effect

### 5. Layer Normalization & Residual Connections

**Pre-LN (Modern):**
```
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

**Post-LN (Original):**
```
x = LayerNorm(x + MultiHeadAttention(x))
x = LayerNorm(x + FFN(x))
```

**Why Pre-LN is preferred:**
- More stable training
- Can train deeper models
- Better gradient flow

## 🔬 Architectural Variants

### GPT (Decoder-Only, Causal)
```
Input → Embedding → Positional Encoding
  → [Masked Self-Attention → FFN] × N layers
  → Output Projection → Next Token Prediction
```

**Characteristics:**
- Causal masking (can only attend to past)
- Autoregressive generation
- Used for: Text generation, completion

### BERT (Encoder-Only, Bidirectional)
```
Input → Embedding → Positional Encoding
  → [Bidirectional Self-Attention → FFN] × N layers
  → Output Projection → MLM / Classification
```

**Characteristics:**
- Bidirectional attention (sees full context)
- Masked Language Modeling pre-training
- Used for: Classification, understanding tasks

### T5 (Encoder-Decoder)
```
Encoder: Input → [Bidirectional Attention → FFN] × N
Decoder: Output → [Masked Self-Attention → Cross-Attention → FFN] × N
```

**Characteristics:**
- Encoder processes input bidirectionally
- Decoder attends to encoder via cross-attention
- Used for: Translation, summarization, seq2seq

## 📊 Computational Complexity

| Component | Complexity | Memory |
|-----------|-----------|---------|
| Self-Attention | O(n² · d) | O(n²) |
| Multi-Head Attention | O(n² · d) | O(n² · h) |
| Feed-Forward | O(n · d²) | O(n · d) |
| **Total per layer** | **O(n² · d + n · d²)** | **O(n²)** |

**Bottleneck:** Self-attention is O(n²) in sequence length
- For n=1024, d=512: ~1M attention operations
- For n=4096, d=512: ~16M attention operations (16x)

**Solutions:**
- Local attention (only attend to nearby tokens)
- Sparse attention (learned or fixed patterns)
- Linear attention (approximate softmax)
- Flash Attention (memory-efficient implementation)

## 🚀 Usage

### Basic GPT Model

```python
from src.models import GPTModel

model = GPTModel(
    vocab_size=50257,
    d_model=768,
    num_layers=12,
    num_heads=12,
    d_ff=3072,
    max_seq_len=1024,
    dropout=0.1
)

# Forward pass
logits = model(input_ids, attention_mask=mask)

# Generate text
generated = model.generate(
    prompt_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50
)
```

### Inspecting Attention

`MultiHeadAttention.get_attention_maps` returns per-head weights that you can plot or analyze:

```python
import torch
from src.attention import MultiHeadAttention

mha = MultiHeadAttention(d_model=64, num_heads=4)
x = torch.randn(1, 10, 64)
head_weights = mha.get_attention_maps(x, x, x)  # one map per head
```

## 🔬 Planned Experiments

None of these has been run yet:

1. **Attention patterns:** do heads in a small trained model specialize?
2. **Positional encodings:** how do sinusoidal, learned, and rotary encodings compare at twice the training length?
3. **Scaling:** how does validation loss change with model size at a fixed data budget?

## 🧪 Testing

Run comprehensive test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

**Test Coverage:**
- ✅ Attention mechanism correctness (weights sum to 1)
- ✅ Multi-head attention output shape
- ✅ Positional encoding properties
- ✅ Causal masking for GPT
- ✅ Gradient flow through transformer blocks
- ✅ Model can overfit small dataset (sanity check)

## 📚 Key Insights

### 1. Attention as Soft Dictionary Lookup

**Intuition:**
```
Query: "What comes after 'cat'?"
Keys: ["The", "cat", "sat", "on"]
Values: [emb_The, emb_cat, emb_sat, emb_on]
→ Softmax similarity between query and keys
→ Weighted sum of values (mostly emb_sat)
```

### 2. Why Scaling Matters

Without scaling (QK^T only):
- For d_k=64, dot products can be ~8 (std)
- Softmax(8) pushes nearly all weight to one position
- Gradients vanish for non-max positions

With scaling (QK^T / sqrt(d_k)):
- Dot products normalized to ~1 (std)
- Softmax distributes weight more evenly
- Better gradient flow

### 3. Position Encoding Trade-offs

| Method | Pros | Cons |
|--------|------|------|
| Sinusoidal | Extrapolates, no params | May not be optimal |
| Learned | Task-specific, flexible | Fixed length, no extrapolation |
| RoPE | Relative, extrapolates | More complex |

**Recommendation:** RoPE for modern models

## 🔮 Future Work

- [ ] Implement local attention and Flash Attention
- [ ] Add sparse attention patterns (Longformer, BigBird)
- [ ] Vision Transformer (ViT) implementation
- [ ] Cross-attention visualization
- [ ] Attention rollout for deeper analysis
- [ ] Memory-efficient training (gradient checkpointing)

## 📖 References

- **Attention is All You Need** (Vaswani et al., 2017) - Original transformer
- **BERT** (Devlin et al., 2018) - Bidirectional encoder
- **GPT-2** (Radford et al., 2019) - Decoder-only scaling
- **RoFormer** (Su et al., 2021) - Rotary position embeddings
- **Flash Attention** (Dao et al., 2022) - Efficient attention

---

*Part of the [AI Research Portfolio](../README.md)*
