# Tool Use & Function Calling

A tool registry with schema validation and a ReAct agent built on it.

**Status:** working registry, calculator tool, and ReAct agent. No benchmark results are published yet.

## Problem

LLM tool calls fail in several ways: the wrong tool, malformed arguments, unhandled execution errors, or a lost thread across multiple steps. This project puts validation and error handling between the model and the tool.

## What Is Implemented

| Module | Contents |
| --- | --- |
| `src/tools/base_tool.py` | Tool interface, parameter validation, Anthropic and OpenAI schema export, and a registry that can flag tools as needing approval |
| `src/tools/calculator.py` | Example arithmetic tool |
| `src/agents/react_agent.py` | ReAct loop (thought, action, observation) using the Anthropic API |

## Setup

```bash
cd 02-tool-use
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY to run the agent
```

## Usage

```python
from src.tools.base_tool import ToolRegistry
from src.tools.calculator import Calculator

registry = ToolRegistry()
registry.register(Calculator())

result = registry.execute("calculator", operation="multiply", a=240, b=0.15)
print(result.success, result.output)

# Invalid parameters return an error result instead of raising
print(registry.execute("calculator", operation="multiply", a=240).error)
```

Running the agent requires an API key and a model ID your account can use:

```python
from src.agents.react_agent import ReActAgent

agent = ReActAgent(model="<model-id>", tools=registry)
result = agent.run("What is 15% of 240?")
```

## Agent Patterns

| Pattern | How it works | Trade-off | Status |
| --- | --- | --- | --- |
| ReAct | Interleaves reasoning and tool calls | Easy to debug, can take extra steps | Implemented |
| Plan-and-execute | Plans all steps, then runs them | Fewer calls, less flexible | Planned |
| Reflexion | Critiques failed attempts and retries | Better recovery, higher latency and cost | Planned |

## Testing

```bash
pytest tests/ -v
```

The 12 tests cover the calculator tool, parameter validation, and schema export. The agent loop has no tests yet.

## Planned

- [ ] Agent loop tests with a mocked client
- [ ] Tool-selection and parameter-accuracy evaluation with a committed dataset
- [ ] Additional tools, plan-and-execute, and Reflexion agents
- [ ] Approval enforcement and rate limiting

## References

- [ReAct (Yao et al., 2023)](https://arxiv.org/abs/2210.03629)
- [Reflexion (Shinn et al., 2023)](https://arxiv.org/abs/2303.11366)
- [Toolformer (Schick et al., 2023)](https://arxiv.org/abs/2302.04761)

## Questions

Open an issue on this repository.

---

*Part of the [AI Research Portfolio](../README.md)*
