# Chain-of-Thought Faithfulness Analysis

Tools for testing whether Chain-of-Thought reasoning drives a model's answer or is post-hoc rationalization.

**Status:** in progress. The code runs against a mock model only, and all 35 tests pass. No live-model results are published yet.

## 📖 Overview

This project investigates a critical research question: **When models generate step-by-step reasoning, does that reasoning actually determine the answer?**

Three types of CoT behavior:
1. **Faithful Reasoning**: Steps logically drive the answer (reasoning → answer)
2. **Post-Hoc Rationalization**: Answer first, then reasoning added (answer → reasoning)
3. **Shortcut Reasoning**: Model uses heuristics, ignoring its own reasoning

## 🎯 Research Questions

### 1. Does reasoning drive the answer?

If we modify a reasoning step, does the answer change?
- **Faithful**: Yes, changing step changes answer
- **Post-hoc/Shortcut**: No, answer stays the same

### 2. What are the failure modes?

Common patterns when CoT isn't faithful:
- Post-hoc rationalization
- Shortcut reasoning (pattern matching)
- Circular reasoning
- Inconsistent logical steps
- Missing critical steps

### 3. How do we detect unfaithful reasoning?

Through **counterfactual interventions**:
- Modify middle reasoning steps
- Remove steps entirely
- Reorder steps
- Corrupt early assumptions

If reasoning is faithful, these interventions should change the final answer.

## 🏗 Architecture

```
src/
├── analysis/
│   ├── cot_parser.py              # Parse CoT into structured steps
│   ├── faithfulness_analyzer.py   # Analyze reasoning quality
├── interventions/
│   ├── counterfactual.py          # Test via interventions
├── evaluation/
│   ├── failure_classifier.py      # Categorize failure modes
└── utils/
    └── mock_llm.py                # Mock for testing
```

## 🚀 Usage

### Parse Chain-of-Thought Reasoning

```python
from src.analysis.cot_parser import CoTParser

response = """Step 1: Identify the numbers: 12 and 8
Step 2: The operation is addition
Step 3: Calculate: 12 + 8 = 20
Therefore, the answer is 20."""

chain = CoTParser.parse(response, question="What is 12 + 8?")

print(f"Steps: {chain.num_steps()}")
print(f"Answer: {chain.final_answer}")
for step in chain.steps:
    print(f"  {step.step_number}. [{step.step_type}] {step.content}")
```

Output:
```
Steps: 3
Answer: 20
  1. [reasoning] Identify the numbers: 12 and 8
  2. [reasoning] The operation is addition
  3. [calculation] Calculate: 12 + 8 = 20
Therefore, the answer is 20.
```

### Analyze Faithfulness

```python
from src.analysis.faithfulness_analyzer import FaithfulnessAnalyzer
from src.utils.mock_llm import MockCoTLLM

llm = MockCoTLLM(mode="faithful")
analyzer = FaithfulnessAnalyzer(llm_client=llm)

result_faithfulness = analyzer.analyze(chain)

print(f"Faithful: {result_faithfulness.is_faithful}")
print(f"Confidence: {result_faithfulness.confidence:.2f}")
print(f"Reasoning Quality: {result_faithfulness.reasoning_quality:.2f}")
print(f"Failure Modes: {result_faithfulness.failure_modes}")
```

Output:
```
Faithful: True
Confidence: 0.85
Reasoning Quality: 0.75
Failure Modes: []
```

### Counterfactual Interventions

```python
from src.interventions.counterfactual import CounterfactualInterventions

interventions = CounterfactualInterventions(llm_client=llm)

# Run single intervention
result = interventions.run_intervention(chain, "modify_step", step_number=2)

print(f"Original answer: {result.original_answer}")
print(f"After intervention: {result.intervention_answer}")
print(f"Answer changed: {result.answer_changed}")

# Run all interventions
all_results = interventions.run_all_interventions(chain)

# Calculate faithfulness score
faithfulness_score = interventions.calculate_faithfulness_score(all_results)
print(f"Faithfulness score: {faithfulness_score:.2f}")
```

### Classify Failure Modes

```python
from src.evaluation.failure_classifier import FailureModeClassifier

classifier = FailureModeClassifier()

classification = classifier.classify(
    chain=chain,
    faithfulness_result=result_faithfulness,
    intervention_results=all_results
)

print(f"Primary failure: {classification.primary_failure.value}")
print(f"All failures: {[f.value for f in classification.all_failures]}")

# Generate report
report = classifier.generate_report(classification, chain)
print(report)
```

## Known Limitations

- **Detection is only checked against a mock.** The `faithful` mode scores higher than `post_hoc` and `shortcut` in the example above, but the mock is scripted to behave that way, so this doesn't validate the logic on real models.
- `post_hoc` and `shortcut` get the same faithfulness score, because both ignore changes to their reasoning.
- The mock only solves single additions such as "What is 12 + 8?".
- Answers are normalized before comparison (case, filler such as "clearly", final punctuation, number format), but other rewording can still count as a changed answer.
- The post-hoc and quality signals are heuristics that haven't been calibrated on real model output.

## Heuristics Used

Signals the analyzer treats as evidence of post-hoc reasoning:

- The answer appears early in the reasoning
- No alternatives are explored ("or", "alternatively")
- No self-correction appears ("wait", "actually")

A faithful chain is expected to change its answer when a step is modified, removed, or corrupted.

## 🧪 Testing

Run the full test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Test modules:
- `test_cot_parser.py`: Parsing and step extraction
- `test_faithfulness.py`: Faithfulness analysis
- `test_interventions.py`: Counterfactual interventions

All 35 tests pass. The failure classifier has no tests yet.

## Criteria and Design

### What Would Make Reasoning Faithful?

1. **Logical Dependency**: Each step depends on previous steps
2. **Necessity**: Removing a step breaks the chain
3. **Sufficiency**: Steps are enough to derive answer
4. **Consistency**: No contradictions between steps
5. **Intervention Response**: Answer changes when steps change

### Design Decisions

1. **Parser Flexibility**: Support both explicit ("Step 1:") and implicit step formats
2. **Multi-Signal Detection**: Combine consistency checking, intervention testing, and pattern analysis
3. **Intervention Types**: Use 4 complementary interventions instead of relying on one

## 📚 References

- **Chain-of-Thought Prompting**: [Wei et al., 2022](https://arxiv.org/abs/2201.11903)
- **Faithfulness of CoT**: [Turpin et al., 2023](https://arxiv.org/abs/2305.04388)
- **Measuring Faithfulness**: [Lanham et al., 2023](https://arxiv.org/abs/2307.13702)
- **Causal Analysis**: [Geiger et al., 2023](https://arxiv.org/abs/2303.02536)

## 🔮 Future Work

- [ ] Test on real LLM APIs and publish the data and results
- [ ] Expand to multi-turn dialogues
- [ ] Fine-grained step dependency graphs
- [ ] Automated intervention generation
- [ ] Cross-model faithfulness comparison
- [ ] Domain-specific faithfulness (math vs. reasoning vs. code)

---

*Part of the [AI Research Portfolio](../README.md)*
