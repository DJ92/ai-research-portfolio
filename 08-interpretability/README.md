# Model Interpretability Toolkit

**Status:** planned. This directory holds the design only. There is no implementation yet.

## Planned Scope

| Component | Purpose |
| --- | --- |
| Attention analysis | Token-to-token weights, head behavior, and layer patterns |
| Logit attribution | Which input tokens influenced an output |
| Perplexity analysis | Per-token and sequence-level surprise |
| Uncertainty | Entropy, top-k probability mass, and calibration |
| Embedding analysis | Similarity and clustering of representations |

## Method Trade-offs

| Method | What it shows | Limitation |
| --- | --- | --- |
| Attention | Token-to-token focus | Does not imply causation |
| Attribution | Input influence on output | Computationally expensive |
| Perplexity | Model uncertainty | Does not explain why |
| Embeddings | Semantic relationships | High-dimensional and hard to visualize |

No single method is a complete explanation, so the toolkit is meant to compare them side by side.

## First Milestones

- [ ] Attention analysis on the GPT model from [09-transformer-architecture](../09-transformer-architecture/)
- [ ] Perplexity and entropy metrics with tests
- [ ] Gradient-based attribution (integrated gradients)

## References

- [What Does BERT Look At? (Clark et al., 2019)](https://arxiv.org/abs/1906.04341)
- [Integrated Gradients (Sundararajan et al., 2017)](https://arxiv.org/abs/1703.01365)
- [Dropout as a Bayesian Approximation (Gal & Ghahramani, 2016)](https://arxiv.org/abs/1506.02142)

## Questions

Open an issue on this repository.

---

*Part of the [AI Research Portfolio](../README.md)*
