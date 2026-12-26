# LLM Pre-training Techniques

**Read the note:** [LLM Pre-training](https://dj92.github.io/tech-notes/notes/llm-pretraining/)

Causal and masked language modeling objectives with a small training loop.

**Status:** objectives implemented and tested (11 tests). The trainer and dataset have no tests yet, and no training results are published.

## 📖 Overview

This project explores **pre-training objectives** that enable language models to learn useful representations from raw text. The goal is to understand **why** different objectives work for different tasks.

### Research Questions

1. **Why does next-token prediction work?** Causal language modeling as a general learning objective
2. **What's the difference between CLM and MLM?** Causal vs masked language modeling tradeoffs
3. **How does data quality affect pre-training?** Impact of data on model capabilities
4. **Do scaling laws hold?** Model size vs performance relationship

## 🎯 Pre-training Objectives

### 1. Causal Language Modeling (CLM)

**Used in:** GPT, GPT-2, GPT-3, LLaMA

**Objective:** Predict next token given all previous tokens

```
Input:  The cat sat on the [MASK]
Target:                    mat

Loss = CrossEntropy(predicted_logits, actual_tokens)
```

**Why it works:**
- Forces model to compress world knowledge (can't predict without understanding)
- Naturally aligns with generation tasks
- Simple and scalable
- No special tokens or masking strategy needed

**Advantages:**
- Direct path to generation
- Efficient: every token is a training example
- No need for special masking

**Disadvantages:**
- Can't look at future context (unidirectional)
- May be harder for understanding tasks

### 2. Masked Language Modeling (MLM)

**Used in:** BERT, RoBERTa, ALBERT

**Objective:** Predict masked tokens given bidirectional context

```
Input:  The cat [MASK] on the mat
Target:        sat

Masking strategy:
- 80% replace with [MASK]
- 10% replace with random token
- 10% keep original (prevents overfitting to [MASK])
```

**Why it works:**
- Bidirectional context provides richer signal
- Denoising objective forces semantic understanding
- More natural for classification/understanding tasks

**Advantages:**
- Bidirectional context (better representations)
- Strong for understanding tasks
- More sample efficient (learns from all tokens)

**Disadvantages:**
- Doesn't directly train for generation
- Requires special masking strategy
- Train/inference mismatch ([MASK] only in training)

### 3. Comparison Table

| Property | CLM (GPT) | MLM (BERT) |
|----------|-----------|------------|
| Context | Unidirectional (left-to-right) | Bidirectional |
| Best for | Generation, completion | Understanding, classification |
| Training efficiency | High (every token) | Medium (only masked tokens) |
| Masking needed | No | Yes (15% of tokens) |
| Special tokens | None | [MASK], [CLS], [SEP] |
| Inference | Same as training | Different (no [MASK]) |

## 📊 What Is Implemented

| Module | Contents |
| --- | --- |
| `src/objectives/clm.py` | Shifted next-token loss, perplexity, and generation |
| `src/objectives/mlm.py` | BERT-style 80/10/10 masking and masked-token loss |
| `src/training/trainer.py` | AdamW, warmup and cosine decay, gradient accumulation, clipping, and validation |
| `src/data/dataset.py` | In-memory token dataset and a random dataset for smoke tests |

## 🔬 Planned Experiments

None of these has been run yet:

1. **CLM vs MLM:** compare convergence and downstream performance at the same model size.
2. **Scaling:** measure loss against model size and compute.
3. **Data quality:** compare filtered and unfiltered corpora at equal token counts.
4. **Learning curves:** track loss, validation perplexity, and gradient norms.

## 🚀 Usage

A smoke-test run on random tokens. Pass any model that maps `input_ids` to logits:

```python
import torch.nn as nn
from src.data.dataset import create_dummy_dataset
from src.objectives import CausalLanguageModeling
from src.training.trainer import PreTrainer

class TinyLM(nn.Module):
    def __init__(self, vocab_size=1000, d_model=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        return self.output(self.embedding(input_ids))

model = TinyLM()
trainer = PreTrainer(
    model=model,
    objective=CausalLanguageModeling(model),
    train_dataset=create_dummy_dataset(num_examples=64, seq_len=32),
    batch_size=8,
    max_steps=10,
    warmup_steps=2,
)
trainer.train()
```

For masked language modeling, use `MaskedLanguageModeling(model, mask_token_id=..., vocab_size=...)` as the objective.

## 🧪 Testing

Run comprehensive test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

**Test Coverage:**
- ✅ CLM loss computation correctness
- ✅ MLM masking strategy (80/10/10 split)
- ✅ Perplexity calculation
- ✅ Padding and special-token handling
- ✅ Gradient flow

## 📚 Key Insights

### 1. Why Next-Token Prediction Works

**Intuition:**
```
To predict the next word, the model must:
- Understand syntax (what's grammatically valid)
- Know facts (what's factually accurate)
- Model context (what makes sense here)
```

This forces compression of world knowledge into parameters.

### 2. CLM vs MLM Trade-offs

| Dimension | CLM Better | MLM Better |
|-----------|------------|------------|
| Generation quality | ✓ | |
| Understanding tasks | | ✓ |
| Sample efficiency | | ✓ |
| Training simplicity | ✓ | |
| Inference speed | ✓ | |

**Recommendation:**
- Use CLM for general-purpose, generation-focused models
- Use MLM for task-specific understanding models

### 3. Scaling Laws

Kaplan et al. (2020) found that loss falls as a power law in model size, data, and compute. Hoffmann et al. (2022) later showed that model size and training tokens should grow together for a fixed compute budget.

### 4. Data Quality Matters

Models learn whatever patterns the corpus contains, so deduplication and filtering matter alongside token count.

## 🔮 Future Work

- [ ] Implement T5-style span corruption
- [ ] Add ELECTRA (replaced token detection)
- [ ] Implement curriculum learning
- [ ] Add multi-task pre-training
- [ ] Compare tokenization strategies (BPE vs WordPiece)
- [ ] Implement efficient data loading (memory mapping)

## 📖 References

- **Language Models are Unsupervised Multitask Learners** (Radford et al., 2019) - GPT-2
- **BERT: Pre-training of Deep Bidirectional Transformers** (Devlin et al., 2018)
- **Scaling Laws for Neural Language Models** (Kaplan et al., 2020)
- **Training Compute-Optimal LLMs** (Hoffmann et al., 2022) - Chinchilla

---

*Part of the [AI Research Portfolio](../README.md)*
