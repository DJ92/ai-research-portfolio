# RAG Components: Chunking and Embedding

**Read the note:** [Long-Context LLMs](https://dj92.github.io/tech-notes/notes/long-context-llms/)

The indexing side of a retrieval-augmented generation system.

**Status:** partial. Chunking and embedding are implemented. Vector storage, retrieval, reranking, generation, and evaluation are not. No benchmark results are published yet.

## What Is Implemented

| Module | Contents |
| --- | --- |
| `src/indexing/chunker.py` | Fixed-size and sentence-based chunkers with overlap, metadata, and character offsets |
| `src/retrieval/embedder.py` | Sentence-Transformers and OpenAI embedders behind one interface |
| `src/retrieval/cuda_embedder.py` | GPU batch embedding with optional FP16, and a CPU/GPU benchmark helper |

`SemanticChunker` exists as an interface but currently falls back to sentence chunking.

## Setup

```bash
cd 03-rag-system
pip install -r requirements.txt
cp .env.example .env   # only needed for OpenAI embeddings
```

## Usage

```python
from src.indexing.chunker import get_chunker

text = "RAG retrieves context first. The model then answers from that context. " * 20
chunker = get_chunker("sentence", chunk_size=512)
chunks = chunker.chunk(text, doc_id="doc_1", metadata={"source": "example"})
print(len(chunks), chunks[0].text[:60])
```

```python
from src.retrieval.embedder import get_embedder

embedder = get_embedder("sentence-transformers")  # downloads a model on first use
vectors = embedder.embed_batch([c.text for c in chunks])
```

## Target Design

```mermaid
graph LR
    A[Documents] --> B[Chunking]
    B --> C[Embedding]
    C -.-> D[Vector store]
    D -.-> E[Retrieval and reranking]
    E -.-> F[Generation with citations]
    F -.-> G[Evaluation]
```

Solid arrows are implemented. Dotted arrows are planned.

## Testing

```bash
pytest tests/ -v
```

The 14 tests cover chunking. The embedders have no tests yet.

## Planned

- [ ] Embedding-based semantic chunking
- [ ] Vector store, hybrid search, and cross-encoder reranking
- [ ] Generation with citations
- [ ] Retrieval metrics (MRR, NDCG, Recall@K) and a chunking comparison with committed data and results

## References

- [RAG Survey (Gao et al., 2024)](https://arxiv.org/abs/2312.10997)
- [Sentence-BERT (Reimers & Gurevych, 2019)](https://arxiv.org/abs/1908.10084)
- [Dense Passage Retrieval (Karpukhin et al., 2020)](https://arxiv.org/abs/2004.04906)
- [RAGAS](https://arxiv.org/abs/2309.15217)

## Questions

Open an issue on this repository.

---

*Part of the [AI Research Portfolio](../README.md)*
