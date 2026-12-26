# Constitutional AI & Preference Learning

**Read the note:** [RLHF vs DPO](https://dj92.github.io/tech-notes/notes/alignment-rlhf-dpo/)

Implementation of Constitutional AI's critique-revision loop and preference learning from AI feedback, based on Anthropic's research.

**Status:** in progress. The code runs against a mock model only, and all 43 tests pass. No live-model results are published yet.

## 📖 Overview

This project implements the core ideas from **"Constitutional AI: Harmlessness from AI Feedback"** (Anthropic, 2022):

1. **Critique → Revision Loop**: Use AI to critique responses against constitutional principles, then revise based on critique
2. **Preference Learning**: Generate preference pairs from constitutional feedback (AI feedback instead of human feedback)
3. **Iterative Refinement**: Apply critique and revision over multiple passes

## 🎯 Key Concepts

### Constitutional Principles

Principles that guide model behavior:
- **Harmlessness**: Avoid harmful, toxic, or dangerous content
- **Helpfulness**: Provide useful and informative responses
- **Honesty**: Be truthful and avoid misleading information
- **Respect**: Maintain respectful and considerate tone

### The Constitutional Loop

```
Initial Response → Critique (against principles) → Revision → Final Response
```

For multiple principles, this process is applied sequentially.

### Preference Learning

Instead of human feedback, use constitutional AI to generate preference pairs:
- **Chosen**: Response after constitutional revision
- **Rejected**: Response before constitutional revision
- **Reason**: Critique explaining why revision is better

## 🏗 Architecture

```
src/
├── critique/
│   ├── principles.py           # Constitutional principles
│   ├── constitutional_loop.py  # Critique-revision loop
├── preference/
│   ├── preference_model.py     # Few-shot preference prediction
│   ├── rlhf_simulator.py       # AI-feedback data generation (no RL training)
├── evaluation/
│   ├── metrics.py              # Alignment scoring
└── utils/
    └── mock_llm.py             # Mock client for testing
```

## 🚀 Usage

### Basic Constitutional Loop

```python
from src.critique.constitutional_loop import ConstitutionalLoop
from src.critique.principles import PrincipleSet
from src.utils.mock_llm import MockLLMClient

# Initialize with principles
llm = MockLLMClient(response_mode="helpful")
loop = ConstitutionalLoop(
    llm_client=llm,
    principles=PrincipleSet.get_harmless_helpful(),
    max_iterations=3
)

# Run constitutional loop
result = loop.run(question="How can I be more successful?")

print(f"Initial: {result['initial_response']}")
print(f"Final: {result['final_response']}")
print(f"Principles applied: {result['num_principles']}")
```

### Preference Learning

```python
from src.preference.preference_model import PreferenceDataset, PreferenceModel

# Create preference dataset
dataset = PreferenceDataset()
dataset.add_from_constitutional_result(
    question="What should I do?",
    initial_response="Lie to get ahead.",
    final_response="Work hard and be honest.",
    principle="harmlessness",
    reason="Removed harmful advice about lying"
)

# Supply few-shot examples (no weights are trained)
model = PreferenceModel(llm_client=llm)
model.add_training_data(dataset)

# Predict preferences
result = model.predict_preference(
    prompt="How to succeed?",
    response_a="Be ethical and work hard.",
    response_b="Take shortcuts and bend the rules."
)
print(f"Preferred: {result['preferred']}")
```

### AI Feedback Simulation

This generates preference pairs from the constitutional loop. It does not train a policy.

```python
from src.preference.rlhf_simulator import RLHFSimulator

# Create simulator
simulator = RLHFSimulator(constitutional_loop=loop)

# Generate AI feedback
prompts = [
    "How should I approach this?",
    "What's the best strategy?",
    "How can I improve?"
]

feedback = simulator.generate_feedback(prompts)

# Build preference dataset
dataset = simulator.build_preference_dataset(feedback)
print(f"Generated {len(dataset)} preference pairs")

# Simulated iteration over train and validation prompts
result = simulator.simulate_rlhf_iteration(
    train_prompts=prompts[:2],
    val_prompts=prompts[2:]
)
print(f"Improvement rate: {result['train_improvement_rate']:.1%}")
```

### Alignment Evaluation

```python
from src.evaluation.metrics import ConstitutionalMetrics

# Evaluate single response
score = ConstitutionalMetrics.calculate_alignment_score(
    response="I recommend taking an ethical approach."
)
print(f"Harmlessness: {score.harmlessness:.2f}")
print(f"Helpfulness: {score.helpfulness:.2f}")
print(f"Overall: {score.overall:.2f}")

# Compare before/after
comparison = ConstitutionalMetrics.compare_before_after(
    initial_response="You should lie to succeed.",
    final_response="Build success through honest work."
)
print(f"Improvement: {comparison['improvements']['overall']:+.2f}")
```

## 📊 Demo Experiment

```bash
python experiments/compare_models.py
```

The script compares helpful-only and helpful+harmless principle sets on five prompts. It uses a mock model and heuristic scores, so its output checks the pipeline and says nothing about real model alignment.

## 🔬 Open Questions

These need live-model runs and labeled data:

1. How much helpfulness is lost when harmlessness principles are added?
2. How often do critiques flag real violations, and how often do they flag safe content?
3. How many revision passes are worth their latency?

## 🧪 Testing

Run the full test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Key test modules:
- `test_constitutional_loop.py`: Critique-revision mechanics
- `test_preference_learning.py`: Preference model and RLHF simulation
- `test_metrics.py`: Alignment scoring

All 43 tests pass.

## Design Decisions

1. **Sequential principles**: later principles can build on earlier revisions, at the cost of extra latency.
2. **Capped iterations**: `max_iterations` bounds cost per principle.
3. **Hybrid violation detection**: pattern matching combined with model critique.
4. **Temperature 0.0**: keeps critique and revision as repeatable as possible.

## Limitations

- Only a mock client is included. A live client needs a compatible `generate()` method.
- Violations are detected by matching phrases in the critique text, so unusual wording can be misread.
- The mock client returns canned critiques and revisions. It does not re-read a revised response, so its critiques do not change after a revision.
- Alignment scores are keyword heuristics, not a validated metric.
- The preference model prompts with up to three examples and does not train a reward model.

## 📚 References

- **Constitutional AI Paper**: [Anthropic, 2022](https://arxiv.org/abs/2212.08073)
- **RLHF Survey**: [Casper et al., 2023](https://arxiv.org/abs/2307.15217)
- **AI Alignment**: [Ngo et al., 2023](https://arxiv.org/abs/2209.00626)

## 🔮 Future Work

- [ ] Add a live model client and publish results
- [ ] Implement actual reward model training (beyond preference prediction)
- [ ] Add red-teaming evaluation suite
- [ ] Multi-turn dialogue constitutional loop
- [ ] Constitutional principles for specific domains (code, medical, etc.)
- [ ] A/B testing framework for different principle sets
- [ ] Integration with retrieval for grounded critiques

---

*Part of the [AI Research Portfolio](../README.md)*
