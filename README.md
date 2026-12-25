# AI Research Portfolio

Implementations of LLM building blocks: transformer internals, training objectives, alignment methods, evaluation, and agents.

These are learning and reference implementations, not production systems. They are tested on toy inputs and mock models, and no trained-model benchmarks are published yet.

## Start Here

- [Transformer Architecture](09-transformer-architecture/) for the most complete implementation
- [Post-Training Methods](11-post-training-methods/) for SFT, reward modeling, and DPO losses
- [Tool Use](02-tool-use/) for schema validation and a ReAct agent

## Projects

### Transformer Foundations

| Project | What is implemented | Tests |
| --- | --- | --- |
| [09 Transformer Architecture](09-transformer-architecture/) | GPT-style model, multi-head attention, sinusoidal, learned, and rotary positions, sampling | 38 pass |
| [10 Pre-Training](10-llm-pre-training/) | Causal and masked language modeling objectives, trainer with warmup and cosine decay | 11 pass |
| [11 Post-Training](11-post-training-methods/) | SFT, Bradley-Terry reward model, DPO loss. The DPO training loop has a known bug, and PPO is planned. | 12 pass |
| [12 Parameter-Efficient Tuning](12-parameter-efficient-tuning/) | LoRA layers with weight merging, 8-bit and 4-bit weight quantization | 8 pass |

### Applied LLM Work

| Project | What is implemented | Tests |
| --- | --- | --- |
| [01 LLM Evaluation](01-llm-evaluation/) | Automated metrics, LLM-as-judge, batch processing | 20, need a model download |
| [02 Tool Use](02-tool-use/) | Tool registry, schema validation, ReAct agent | 12 pass |
| [03 RAG Components](03-rag-system/) | Chunking and embedding. Retrieval and generation are planned. | 14 pass |
| [04 Prompt Engineering](04-prompt-engineering/) | Zero-shot, few-shot, and chain-of-thought | 9 pass |

### In Progress

| Project | What is implemented | Tests |
| --- | --- | --- |
| [05 Agent Safety](05-agent-safety/) | Pattern-based prompt injection detector | 6 of 11 pass |
| [06 Constitutional AI](06-constitutional-ai/) | Critique-revision loop and preference data, run against a mock model | 32 of 34 pass |
| [07 Chain-of-Thought Faithfulness](07-cot-faithfulness/) | Reasoning parser, interventions, and failure classifier, run against a mock model | 22 of 26 pass |
| [08 Interpretability](08-interpretability/) | Design only | None |

Test results are from December 2026.

## Running a Project

```bash
cd 09-transformer-architecture
pip install -r requirements.txt
pytest tests/ -v
```

Each project has its own README and requirements. Projects 01, 02, and 04 need an API key to call a live model.

## Next Steps

1. Fix the DPO training loop in project 11 and the failing tests in projects 05, 06, and 07.
2. Publish one reproducible benchmark with its data, config, and results.
3. Run projects 06 and 07 against live models.

## Related Work

- [Technical notes](https://dj92.github.io/interview-notes)
- [GenAI](https://github.com/DJ92/genai)
- [ML System Design](https://github.com/DJ92/ml-system-design)
