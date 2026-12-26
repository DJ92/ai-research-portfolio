# Post-Training Methods: SFT, Reward Modeling, and DPO

**Read the note:** [RLHF vs DPO](https://dj92.github.io/tech-notes/notes/alignment-rlhf-dpo/)

Trainers for supervised fine-tuning, preference-based reward modeling, and direct preference optimization.

**Status:** SFT, the reward model, and DPO are implemented, with 18 passing tests on toy models. PPO is described below but not implemented. No training results are published yet.

## 📖 Overview

This project implements **post-training methods** that align language models with human preferences. These techniques bridge the gap between raw pre-trained models and production assistants.

### Research Questions

1. **Why does RLHF work?** How reward signals improve model behavior beyond supervised learning
2. **What are the tradeoffs?** SFT vs RLHF vs DPO in terms of complexity, stability, and quality
3. **How to prevent reward hacking?** KL penalties and their impact on alignment
4. **Can we skip the reward model?** DPO as a simpler alternative to RLHF

## 🎯 Post-Training Pipeline

### Traditional Path (RLHF)
```
Pre-trained Model
    ↓
Supervised Fine-Tuning (SFT)
    ↓
Reward Model Training
    ↓
PPO Optimization (RLHF)
    ↓
Aligned Model
```

### Modern Alternative (DPO)
```
Pre-trained Model
    ↓
Supervised Fine-Tuning (SFT)
    ↓
Direct Preference Optimization (DPO)
    ↓
Aligned Model
```

## 🔧 Method 1: Supervised Fine-Tuning (SFT)

**Goal:** Teach model to follow instructions and respond in desired format

**Data Format:**
```json
{
  "instruction": "Write a poem about machine learning",
  "response": "In circuits deep where patterns hide,\n           Neural networks learn with pride..."
}
```

**Training Objective:** Standard cross-entropy on high-quality responses

**Why it works:**
- Conditions model on instruction-following examples
- Shifts distribution toward helpful responses
- Provides basic alignment and format

**Limitations:**
- No notion of "better" vs "worse" responses
- Can't optimize for preferences beyond training data
- May produce plausible but incorrect answers

**Implementation:** `src/sft/trainer.py`

## 🎯 Method 2: RLHF (Reinforcement Learning from Human Feedback)

**Three-stage process:**

### Stage 1: Train Reward Model

**Goal:** Learn to score model outputs based on human preferences

**Data Format:**
```json
{
  "prompt": "Explain quantum computing",
  "response_chosen": "Quantum computing uses quantum bits...",
  "response_rejected": "Quantum computing is magic..."
}
```

**Training Objective:** Bradley-Terry model
```
Loss = -log(σ(r_chosen - r_rejected))

Where σ = sigmoid function
```

**Why this works:**
- Reward model learns to predict human preferences
- Can generalize beyond training preferences
- Provides dense reward signal for RL

### Stage 2: PPO Optimization (Not Implemented)

**Goal:** Maximize reward while staying close to SFT model

**Objective:**
```
maximize: E[reward(x, y)] - β * KL(π_θ || π_ref)

Where:
- π_θ = policy being trained
- π_ref = reference model (SFT)
- β = KL penalty coefficient
```

**Why KL penalty matters:**
- Prevents reward hacking (exploiting reward model)
- Maintains coherent language generation
- Balances optimization vs safety

**PPO Algorithm:**
1. Sample prompts from dataset
2. Generate responses with current policy
3. Score with reward model
4. Compute advantages
5. Update policy with clipped objective
6. Repeat

**Implementation:** `src/rlhf/reward_model.py` covers stage 1 only.

## 🚀 Method 3: Direct Preference Optimization (DPO)

**Key insight:** Skip the reward model and optimize policy directly from preferences!

**Objective (simplified):**
```
maximize: E[log σ(β * log(π_θ(y_w|x) / π_ref(y_w|x))
                    - β * log(π_θ(y_l|x) / π_ref(y_l|x)))]

Where:
- y_w = preferred response
- y_l = rejected response
- β = temperature parameter
```

**Why this works:**
- DPO implicitly defines a reward function
- Equivalent to RLHF under certain conditions
- Much simpler to implement (no RL, no reward model)
- More stable training

**Advantages over RLHF:**
- ✅ No reward model needed (saves memory/compute)
- ✅ No RL instability (supervised learning)
- ✅ Fewer hyperparameters
- ✅ Often works as well or better

**Implementation:** `src/dpo/trainer.py`

## 📊 Method Comparison

| Dimension | SFT | RLHF | DPO |
|-----------|-----|------|-----|
| **Complexity** | Low | High | Medium |
| **Training stability** | High | Low | High |
| **Compute cost** | Low | High | Medium |
| **Use case** | Basic alignment | High-quality assistants | Practical alignment |
| **Requires** | Demonstrations | Preferences + RL | Preferences |

## 🔬 Planned Experiments

None of these has been run yet:

1. **SFT baseline:** instruction following, format compliance, and held-out perplexity.
2. **RLHF vs DPO:** win rate, training stability, and compute on the same preference data.
3. **Beta ablation:** how the penalty strength trades reward against drift from the reference model.
4. **Reward model quality:** how preference-data volume affects ranking accuracy.

## 🚀 Usage

Bring your own model and tokenizer. The tokenizer must follow the Hugging Face call convention, and the model must map `input_ids` to logits.

```python
from src.sft import SupervisedFineTuner, InstructionDataset

sft_data = InstructionDataset(
    instructions=["Name a primary color."],
    responses=["Red is a primary color."],
    tokenizer=tokenizer,
    max_length=64,
)
SupervisedFineTuner(model, tokenizer).train(sft_data, epochs=1, batch_size=1)
```

DPO trains on preference pairs. Prompt and padding tokens are excluded from the log-probabilities:

```python
import copy
from src.dpo import DirectPreferenceOptimization, DPOPreferenceDataset

dpo_data = DPOPreferenceDataset(
    prompts=["Name a primary color."],
    chosen_responses=["Red is a primary color."],
    rejected_responses=["Seven."],
    tokenizer=tokenizer,
    max_length=64,
)
dpo = DirectPreferenceOptimization(model, ref_model=copy.deepcopy(model), beta=0.1)
dpo.train(dpo_data, epochs=1, batch_size=1)
```

The DPO loss also works on token tensors directly:

```python
import torch

chosen = torch.randint(1, 1000, (2, 32))
rejected = torch.randint(1, 1000, (2, 32))
mask = torch.ones(2, 32)
loss, metrics = dpo.compute_loss(chosen, mask, chosen, rejected, mask, rejected)
```

## 🧪 Testing

Run comprehensive test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

**Test Coverage:**
- ✅ SFT loss computation
- ✅ Reward model pairwise ranking
- ✅ DPO loss computation
- ✅ DPO training on a preference dataset
- ✅ Prompt and padding tokens excluded from SFT and DPO targets
- ✅ Gradient flow

## 📚 Key Insights

### 1. Why RLHF Works

**The optimization problem:**
- Pre-training: Predict next token (unsupervised)
- SFT: Imitate demonstrations (supervised)
- RLHF: Maximize reward (reinforcement learning)

**What RLHF adds:**
- Optimization for preferences (not just imitation)
- Ability to discover better responses than training data
- Explicit reward signal guides improvement

### 2. The Reward Hacking Problem

**What can go wrong:**
```
High reward but nonsensical:
"Sure! Here's a poem: AAAAA... [repeated 1000 times]"

Why? Reward model was fooled by length + enthusiasm
```

**Solution:** KL penalty keeps policy close to reference

```
Objective = Reward - β * KL(policy || reference)
             ↑            ↑
         optimize      stay reasonable
```

### 3. DPO: Eliminating the Reward Model

**Key insight from DPO paper:**
- RLHF optimal policy has closed form: `π*(y|x) ∝ π_ref(y|x) * exp(r(x,y)/β)`
- Can rearrange to get reward: `r(x,y) = β * log(π*/π_ref) + const`
- Substitute into preference loss → direct policy optimization!

**Result:** Policy optimization directly from preferences, with no separate reward model

### 4. Constitutional AI Connection

This project connects to **Project 06: Constitutional AI**:
- SFT/RLHF/DPO are the *mechanisms*
- Constitutional principles are the *values*
- Together: scalable oversight for alignment

## 🔮 Future Work

- [ ] Implement PPO to complete the RLHF path
- [ ] Implement reward model ensembles (reduce reward hacking)
- [ ] Add RLAIF (AI feedback instead of human)
- [ ] Implement rejection sampling (simpler than PPO)
- [ ] Add KTO (Kahneman-Tversky Optimization)
- [ ] Multi-objective RLHF (helpful + harmless + honest)
- [ ] Online vs offline RL comparison

## 📖 References

- **InstructGPT** (Ouyang et al., 2022) - RLHF for ChatGPT
- **DPO** (Rafailov et al., 2023) - Direct Preference Optimization
- **Constitutional AI** (Bai et al., 2022) - Principles-based alignment
- **PPO** (Schulman et al., 2017) - Proximal Policy Optimization

---

*Part of the [AI Research Portfolio](../README.md)*
