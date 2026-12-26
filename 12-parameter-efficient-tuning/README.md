# Parameter-Efficient Fine-Tuning (PEFT)

**Read the note:** [LoRA and Quantization](https://dj92.github.io/tech-notes/notes/peft-lora-quantization/)

LoRA layers and weight quantization in PyTorch.

**Status:** LoRA and quantized linear layers are implemented, with 8 passing tests. QLoRA training is described below but not implemented. No fine-tuning results are published yet.

## 📖 Overview

This project explores **parameter-efficient fine-tuning** methods that dramatically reduce the computational cost of adapting large models while maintaining quality.

### Research Questions

1. **Why does low-rank adaptation work?** Understanding the intrinsic dimensionality of model updates
2. **What's the memory/quality tradeoff?** LoRA rank vs performance
3. **How does quantization affect learning?** QLoRA enables fine-tuning on consumer GPUs
4. **When to use full fine-tuning vs PEFT?** Decision framework

## 🎯 The PEFT Challenge

**Problem:** Fine-tuning large models is expensive
- GPT-3 (175B params): ~350GB memory for full fine-tuning
- Requires expensive GPUs (A100 80GB)
- Slow training and high cost

**Solution:** Update only a small subset of parameters
- LoRA trains two small matrices per adapted layer
- QLoRA adds a 4-bit base model. Dettmers et al. (2023) report fine-tuning a 65B model on a single 48GB GPU

## 🔧 Method 1: LoRA (Low-Rank Adaptation)

**Key Insight:** Model weight updates have low intrinsic rank

**Hypothesis:** During fine-tuning, `ΔW` can be decomposed as:
```
ΔW = BA  where B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), r << min(d,k)
```

**Architecture:**
```
Original: h = W₀x
LoRA:     h = W₀x + BAx = (W₀ + BA)x

Where:
- W₀: Frozen pre-trained weights
- B, A: Trainable low-rank matrices
- r: Rank (typically 1-64)
```

**Why it works:**
- Most information in weight updates is redundant
- Low-rank constraint acts as regularization
- Intrinsic dimensionality << parameter count

**Memory savings:**
```
Full FT:  Store gradients for all params → d × k
LoRA:     Store gradients for B, A → d×r + r×k

Example: d=4096, k=4096, r=8
Full FT:  16M parameters
LoRA:     65K parameters (0.4% of full)
```

**Implementation:**
```python
import torch
import torch.nn as nn
from src.lora import LoRALinear

# Replace linear layer with LoRA
original_layer = nn.Linear(4096, 4096)
lora_layer = LoRALinear(
    in_features=4096,
    out_features=4096,
    rank=8,
    alpha=16,  # Scaling factor
    pretrained_weight=original_layer.weight
)

# Forward pass
output = lora_layer(torch.randn(2, 4096))  # = W₀x + (α/r) * BAx
```

### LoRA Hyperparameters

**Rank (r):**
- r=1: Minimal params, may underfit
- r=4-8: Good balance for most tasks
- r=64: Nearly full capacity

**Alpha (α):**
- Scaling factor: `scaling = α / r`
- Typical: α = 2r (scaling = 2)
- Higher α = stronger adaptation

**Target Modules:**
- Query/Key projections: Most impactful
- Value projection: Also beneficial
- MLP: Can help but less critical

## 🔬 Method 2: Quantization + LoRA (QLoRA)

This repository implements the quantized layers. Combining them with LoRA for training is planned.

**Idea:** Quantize base model to 4-bit, fine-tune with LoRA

**Architecture:**
```
4-bit Quantized Base Model (W₀_quantized)
    ↓
Dequantize on-the-fly
    ↓
Add LoRA updates (full precision)
    ↓
Forward pass
```

**Memory savings:**
```
Full precision:  W ∈ ℝ^(d×k)  → d×k × 32 bits
4-bit quantized: W ∈ {0..15}   → d×k × 4 bits  (8× reduction!)
LoRA updates:    B,A ∈ ℝ       → (d+k)×r × 32 bits (tiny)
```

**Example: 7B model**
- Full precision: 28GB
- 4-bit quantized: 3.5GB
- +LoRA (r=8): 3.5GB + ~20MB

**Implementation:**
```python
from src.quantization import QuantizedLinear

layer = QuantizedLinear(512, 512, bits=8)
layer.quantize_weight(torch.randn(512, 512))
print(layer.memory_footprint())
```

`convert_linear_to_quantized` replaces the linear layers in an existing model. In this implementation, 4-bit values are stored one per byte, so they take the same space as 8-bit weights.

## 🔬 Planned Experiments

None of these has been run yet:

1. **Rank ablation:** quality at ranks 1 to 64 against full fine-tuning.
2. **Memory vs quality:** peak memory for full fine-tuning, LoRA, and QLoRA.
3. **Target modules:** query, key, value, output, and MLP combinations.

## 🚀 Usage

```python
import torch
import torch.nn as nn
from src.lora import (
    LoRALinear,
    count_parameters,
    get_lora_state_dict,
    mark_only_lora_as_trainable,
)

model = nn.Sequential(LoRALinear(512, 512, rank=8, alpha=16), nn.ReLU(), nn.Linear(512, 10))
mark_only_lora_as_trainable(model)
total, trainable = count_parameters(model)

optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)

# Save only the adapter weights
torch.save(get_lora_state_dict(model), "lora_weights.pt")

# Merge into a standard linear layer for inference
model[0] = model[0].merge_weights()
```

## 🧪 Testing

Run comprehensive test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

**Test Coverage:**
- ✅ LoRA forward pass and parameter counts
- ✅ Merging LoRA weights
- ✅ LoRA-only state dict
- ✅ 8-bit quantization and memory footprint

## 📚 Key Insights

### 1. Why Low-Rank Works

The LoRA paper builds on evidence that fine-tuning has low intrinsic dimension: adapting to a new task needs far fewer degrees of freedom than the full parameter count.

### 2. Rank Selection

**Rules of thumb:**
- r=1-4: Simple tasks (classification, Q&A)
- r=8-16: General instruction following
- r=32-64: Complex reasoning, code generation
- r=64+: Approaching full fine-tuning

**Tradeoff:** Higher rank = more capacity but more parameters

### 3. LoRA vs Full Fine-Tuning

**When to use LoRA:**
- ✅ Limited compute/memory
- ✅ Multiple task-specific adapters
- ✅ Quick experimentation
- ✅ Catastrophic forgetting is a concern

**When to use Full FT:**
- ✅ Maximum quality required
- ✅ Abundant compute
- ✅ Single-task deployment
- ✅ Major distribution shift

## 🔮 Future Work

- [ ] Combine quantized layers with LoRA for QLoRA training
- [ ] Pack 4-bit weights two per byte
- [ ] Implement AdaLoRA (adaptive rank allocation)
- [ ] Add IA³ (Infused Adapter by Inhibiting and Amplifying)
- [ ] Implement DoRA (Weight-Decomposed Low-Rank Adaptation)
- [ ] Multi-LoRA inference (switch adapters dynamically)
- [ ] LoRA + Mixture of Experts (MoE)
- [ ] Quantization-aware LoRA training

## 📖 References

- **LoRA** (Hu et al., 2021) - Low-Rank Adaptation of Large Language Models
- **QLoRA** (Dettmers et al., 2023) - Efficient Finetuning of Quantized LLMs
- **AdaLoRA** (Zhang et al., 2023) - Adaptive Budget Allocation
- **DoRA** (Liu et al., 2024) - Weight-Decomposed Low-Rank Adaptation

---

*Part of the [AI Research Portfolio](../README.md)*
