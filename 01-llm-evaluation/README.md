# LLM Evaluation Framework

**Read the note:** [LLM Evaluation](https://dj92.github.io/tech-notes/notes/llm-evaluation/)

Building blocks for evaluating LLM outputs with automated metrics and an LLM-as-judge.

**Status:** working components with unit tests. No benchmark results are published yet.

## Problem

- Overlap metrics such as BLEU and ROUGE miss semantic quality.
- Human evaluation is expensive and hard to scale.
- Different tasks need different evaluation criteria.

## What Is Implemented

| Module | Contents |
| --- | --- |
| `src/evaluation/automated_metrics.py` | BLEU, ROUGE, embedding similarity, exact match, token F1, distinct n-grams, self-BLEU |
| `src/evaluation/llm_judge.py` | Per-criterion 1-5 scoring with JSON parsing and cost tracking |
| `src/models/llm_client.py` | Anthropic and OpenAI clients behind one interface, with latency and cost per call |
| `src/data_pipeline/batch_processor.py` | Parallel batch processing with retries and checkpointing |

## Setup

```bash
git clone https://github.com/DJ92/ai-research-portfolio.git
cd ai-research-portfolio/01-llm-evaluation
pip install -r requirements.txt
cp .env.example .env   # add your API keys
```

## Usage

```python
from src.evaluation.automated_metrics import AutomatedMetrics
from src.evaluation.llm_judge import LLMJudge

metrics = AutomatedMetrics()
scores = metrics.evaluate(
    prediction="Paris is the capital of France.",
    reference="The capital of France is Paris.",
    metrics=["bleu", "rouge", "semantic_similarity"],
)

# Requires an API key and a model ID your account can use
judge = LLMJudge(model="<model-id>")
results = judge.evaluate(
    question="What is the capital of France?",
    response="Paris is the capital of France.",
    criteria=["correctness", "completeness"],
)
print(results["correctness"].score, results["correctness"].reasoning)
```

## Testing

```bash
pytest tests/ -v
```

The 20 tests cover the automated metrics and download a sentence-transformers model on first run. The judge, API clients, and batch processor have no tests yet.

## Planned

- [ ] Runnable evaluation and model-comparison scripts with committed datasets, configs, and results
- [ ] Judge-human agreement study with published annotations
- [ ] Human annotation workflow
- [ ] Multi-turn conversation evaluation

## References

- [LLM-as-a-Judge (Zheng et al., 2023)](https://arxiv.org/abs/2306.05685)
- [TruthfulQA](https://arxiv.org/abs/2109.07958)

## Questions

Open an issue on this repository.

---

*Part of the [AI Research Portfolio](../README.md)*
