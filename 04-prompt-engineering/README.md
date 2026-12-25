# Prompt Engineering Techniques

Zero-shot, few-shot, and chain-of-thought prompting behind one interface.

**Status:** three techniques implemented. No benchmark results are published yet.

## What Is Implemented

`src/techniques/base.py` contains:

- `ZeroShot`, `FewShot`, and `ChainOfThought`, each with a `build_prompt` method
- A shared `execute` method that calls the Anthropic API and records latency, tokens, and estimated cost

## Setup

```bash
cd 04-prompt-engineering
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY
```

## Usage

```python
from src.techniques.base import FewShot

technique = FewShot(
    instruction="Classify the sentiment as positive or negative.",
    examples=[
        {"input": "Great product, exceeded expectations!", "output": "positive"},
        {"input": "Waste of money, broke after one day.", "output": "negative"},
    ],
    model="<model-id>",  # a model ID your account can use
)
print(technique.build_prompt("Pretty good but could be better."))

# Calls the API
result = technique.execute("Pretty good but could be better.")
```

## Choosing a Technique

| Technique | Consider it when | Trade-off | Status |
| --- | --- | --- | --- |
| Zero-shot | The task is simple and well defined | Cheapest, least control over format | Implemented |
| Few-shot | You need a specific format or domain convention | Longer prompts, sensitive to example choice | Implemented |
| Chain-of-thought | The task needs multi-step reasoning | Longer outputs, higher latency | Implemented |
| Self-consistency | Reasoning varies between samples and errors are costly | Multiplies cost by the number of samples | Planned |
| ReAct | The task needs external information or computation | Multiple turns and tool errors | See [02-tool-use](../02-tool-use/) |
| Tree-of-thoughts | Several solution paths are worth exploring | Many calls per answer | Planned |

## Prompt Guidelines

- State the task, format, and length instead of a bare "summarize this".
- Give the model the role and context a person would need.
- Use delimiters to separate instructions from input text.
- Specify the output schema when code will parse the response.
- Say what to do with ambiguous, empty, or out-of-scope input.

## Testing

```bash
ANTHROPIC_API_KEY=dummy pytest tests/ -v
```

The 9 tests cover prompt construction and make no API calls, but the constructors require the variable to be set.

## Planned

- [ ] Task evaluator with committed datasets and results
- [ ] Self-consistency and tree-of-thoughts
- [ ] Few-shot example selection and automated prompt optimization

## References

- [Chain-of-Thought Prompting (Wei et al., 2022)](https://arxiv.org/abs/2201.11903)
- [Self-Consistency (Wang et al., 2022)](https://arxiv.org/abs/2203.11171)
- [Tree of Thoughts (Yao et al., 2023)](https://arxiv.org/abs/2305.10601)
- [Automatic Prompt Engineer (Zhou et al., 2022)](https://arxiv.org/abs/2211.01910)

## Questions

Open an issue on this repository.

---

*Part of the [AI Research Portfolio](../README.md)*
