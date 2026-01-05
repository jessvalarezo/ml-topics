# Harry Potter RAG System

A demonstration of Retrieval-Augmented Generation (RAG) using Harry Potter PDF content. This repository contains two implementations: a basic RAG system and an improved version with more production-aligned design choices.

---

## Metacognition: Planning Your Learning Journey

Before diving into the code, take a moment to reflect on your learning approach:

**What do I know about RAG in the real-world? Where have I heard about it before?** (Activate Prior Knowledge)

*[Your answer here - think about where you've encountered RAG, retrieval systems, or similar concepts]*

**How do I best learn about new technical concepts?** (What's worked for me in the past)

*[Your answer here - reflect on your learning style: do you prefer hands-on coding, reading documentation, watching videos, etc.?]*

**What resources do I need to have handy before setting off on this learning journey?** (What's my plan and learning strategy)

*[Your answer here - what tools, time, or resources will help you learn effectively?]*

---

## What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that combines information retrieval with language model generation. Instead of relying solely on a model's training data, RAG:

1. **Retrieves** relevant context from your documents based on the query
2. **Augments** the query with this retrieved context
3. **Generates** an answer using both the query and the retrieved context

This allows language models to answer questions about specific documents they were not trained on, while also enabling traceability to source documents.

---

## RAG Pipeline Overview

```
PDF Document
    ↓
Extract Text
    ↓
Split into Chunks
    ↓
Generate Embeddings (vector representations)
    ↓
Store in Vector Index (FAISS)
    ↓
[User Query]
    ↓
Convert Query to Embedding
    ↓
Search for Similar Chunks
    ↓
Retrieve Top-K Results
    ↓
(Optional) Rerank Results
    ↓
Send to LLM with Context
    ↓
Generate Answer
```

---

## Files Overview

* **`basic.py`**: Minimal RAG implementation demonstrating core retrieval concepts
* **`improved.py`**: Enhanced version with sentence-aware chunking, cosine similarity, reranking, and metadata tracking
* **`harry_potter.pdf`**: Source document used locally for this demonstration

---

## Models Used

All models used in this project are **open source** and available on Hugging Face:

### `all-MiniLM-L6-v2` (SentenceTransformer)

* **Purpose**: Generates embeddings for text chunks and user queries
* **Architecture**: BiEncoder (encodes queries and documents independently)
* **Embedding Dimension**: 384
* **License**: Apache 2.0
* **Notes**: Lightweight and optimized for fast semantic retrieval

### `cross-encoder/ms-marco-MiniLM-L-6-v2`

* **Purpose**: Reranks retrieved chunks for higher precision (used in `improved.py` only)
* **Architecture**: CrossEncoder (jointly encodes query–document pairs)
* **License**: Apache 2.0
* **Training Data**: MS MARCO dataset (web search relevance)

Both models are downloaded automatically on first use. No API keys are required.

---

## Quick Start

### Installation

```bash
pip install PyPDF2 faiss-cpu numpy sentence-transformers
```

### Running Basic RAG

```bash
python basic.py
```

### Running Improved RAG

```bash
python improved.py
```

---

## Terminology Glossary

### Core RAG Concepts

**RAG (Retrieval-Augmented Generation)**

* See "What is RAG?" section above for full explanation

**Chunk / Chunking**

* **Chunk**: A contiguous span of text extracted from a document
* **Chunking**: Splitting documents into smaller units for retrieval. Chunking improves retrieval precision and respects model context limits.
* **Chunk size**: Typically 400–500 words (≈600–800 tokens, model-dependent)
* **Overlap**: 10–20% shared content between adjacent chunks to preserve boundary context
* If a single sentence exceeds the target chunk size, it is placed in its own chunk

**Sentence-Aware Chunking**

* Chunking that respects sentence boundaries
* Never splits sentences mid-way
* Produces semantically coherent retrieval units

**Embedding / Vector Embedding**

* A dense numerical representation of text as a vector (list of numbers)
* Example: `[2.33, 0.34, ..., 0.10]` - a 384-dimensional vector representing text meaning
* **Key insight**: The vector space is constructed by the embedding model's training process; it is not inherent to the words themselves. What is "near" or "far" depends on the model's training data, objective function, and architecture
* **Semantic capture**: Words or phrases with similar meanings have vectors that are closer together in this learned space
* **Embedding dimension**: Vector size (e.g., 384 for all-MiniLM-L6-v2)
* **Normalized embeddings**: Vectors scaled to unit length for cosine similarity

**The Challenge of Capturing Meaning**

Capturing semantic meaning was once a major challenge. Early models didn't understand context.

**Example:**
* Sentence 1: "The bat flew out of the cave at dusk."
* Sentence 2: "He swung the bat and hit a home run."

In earlier models, "bat" would have the same embedding in both sentences. With contextualized word embeddings (introduced through the "Attention Is All You Need" architecture), models now understand meaning in context.

**Applications of Embeddings**

* **LLMs**: Input tokens are converted to token embeddings
* **Semantic Search (Vector/Neural Search)**: Enables meaning-based retrieval
* **Retrieval Augmented Generation (RAG)**: Sentence embeddings allow efficient retrieval of relevant chunks

**How Embeddings Support RAG**

One key limitation of LLMs is that their knowledge is solely based on training data. RAG overcomes this by retrieving relevant external information to include in prompts.

* **Embeddings**: Convert text into high-dimensional vectors capturing meaning. Similar concepts are positioned closer together in vector space (e.g., "Polyjuice Potion recipe" and "Potion for transformation" have similar vectors)
* **Vector Stores**: Organize and store vectors for efficient search and retrieval
* **Retriever**: Finds the most relevant text chunks based on a user query and passes them to the LLM, enabling grounded, contextually accurate responses

**Vector Index (FAISS)**

* A data structure optimized for similarity search over high-dimensional vectors
* FAISS is a vector indexing library, not a traditional database

**Similarity Search**

* Finds document chunk embeddings that are closest to a query embedding
* Converts the user's question into a vector, then searches the indexed chunks to find the most semantically similar ones
* Uses mathematical distance/similarity metrics (L2 distance or cosine similarity) to rank chunks by relevance
* Returns the top-K most similar chunks, which are then used as context for answer generation

---

### Distance and Similarity Metrics

**L2 Distance (Euclidean Distance)**

* **What it measures**: Straight-line distance between two points in space
* **How to think about it**: Like measuring the distance between two cities on a map
* **Formula**: √(Σ(xᵢ - yᵢ)²) - square root of sum of squared differences
* **Range**: 0 (identical) to ∞ (very different)
* **Interpretation**: Lower distance = more similar
* **Example**: If two vectors are [1, 0] and [0, 1], L2 distance = √2 ≈ 1.41

**Cosine Similarity**

* **What it measures**: The angle between two vectors (direction, not magnitude)
* **How to think about it**: Whether two vectors point in the same direction, regardless of their length
* **Formula**: (A · B) / (||A|| × ||B||) - dot product divided by product of magnitudes
* **Range**: -1 (opposite directions) to 1 (same direction)
* **Interpretation**: Higher value = more similar direction
* **Why it's good for text**: Two documents can be similar even if one is much longer than the other
* **Example**: "I love cats" and "I really love cats a lot" have high cosine similarity despite different lengths

**Inner Product (Dot Product)**

* **What it measures**: Sum of element-wise multiplications: A·B = Σ(aᵢ × bᵢ)
* **How to think about it**: A raw mathematical operation that combines two vectors
* **Range**: Unbounded (can be any real number)
* **Key insight**: When vectors are normalized (unit length), inner product = cosine similarity
* **Why it matters**: FAISS can compute inner product very efficiently, so we use it as a shortcut for cosine similarity

**Normalization**

* Scales a vector to unit length (length = 1): v_normalized = v / ||v||
* **Effect**: All normalized vectors lie on a unit sphere, and inner product directly equals cosine similarity

**Key Differences Summary**

| Metric | Measures | Range | Best For |
|--------|----------|-------|----------|
| **L2 Distance** | Straight-line distance | 0 to ∞ | When magnitude matters |
| **Cosine Similarity** | Angle/direction | -1 to 1 | When direction matters more than size (text similarity) |
| **Inner Product** | Raw vector combination | Unbounded | Computational shortcut (equals cosine when normalized) |

**Why We Use Cosine Similarity for Text**

Text embeddings often have different magnitudes (longer documents = larger vectors), but we care more about semantic direction. Cosine similarity ignores magnitude and focuses on direction, making it better for semantic similarity.

---

### Model Architectures

**BiEncoder**

* Encodes queries and documents independently
* Enables fast approximate retrieval
* Used in the first retrieval stage

**CrossEncoder**

* Jointly encodes query–document pairs (sees both together)
* Models fine-grained relevance interactions between query and document
* Slower but more accurate than BiEncoders
* Used for reranking a small candidate set

**Reranking (Two-Stage Retrieval)**

* **Stage 1**: Broad retrieval using a BiEncoder (fast, gets many candidates)
* **Stage 2**: Precise reranking using a CrossEncoder (slow but accurate, refines to best matches)

**Why Use CrossEncoder for Reranking?**

* **Problem with BiEncoder**: Encodes query and documents separately, missing subtle relevance signals that only appear when seeing them together
* **CrossEncoder advantage**: Processes query+document as a pair, identifying complex relevance patterns
* **Trade-off**: Much slower (can't pre-compute document embeddings), so only used on a small candidate set (e.g., top 10 → rerank to top 3)
* **Result**: Better precision - final top results are more relevant to the query

---

### Scoring Terms

**Top-K**

* The K highest-ranked results returned by a retrieval step

**Logit (Raw Logit)**

* Unnormalized output of a neural network
* For CrossEncoders, logits represent relative relevance
* Only meaningful for ranking documents within the same query

---

### PDF-Specific Terms

**PDF Page Index (Physical Order)**

* The sequential position of a page in the PDF file
* Distinct from printed page numbers
* Used for traceability in this demo

---

## Key Differences: Basic vs Improved

| Feature            | Basic       | Improved                                     |
| ------------------ | ----------- | -------------------------------------------- |
| Chunking           | Word-based  | Sentence-aware                               |
| Text Preprocessing | Minimal     | Hyphenation repair, whitespace normalization |
| Page Tracking      | ❌           | ✅ PDF page index                             |
| Similarity Metric  | L2 distance | Cosine similarity (inner product)            |
| Embedding Batching | ❌           | ✅                                            |
| Reranking          | ❌           | ✅ CrossEncoder                               |
| Output Format      | Plain text  | Structured with metadata                     |

---

## How It Works

### Basic RAG Flow

1. Extract text from the PDF
2. Split text into overlapping word-based chunks
3. Generate embeddings for each chunk
4. Index embeddings using FAISS (`IndexFlatL2`)
5. Embed the query and retrieve Top-K chunks
6. Return chunks with distance-based similarity scores

Similarity scores are derived from L2 distance using a monotonic transformation (e.g., `1 / (1 + distance)`). These values are relative and should not be interpreted as probabilities.

---

### Improved RAG Flow

1. Extract text with PDF page metadata
2. Preprocess text (fix hyphenation, normalize whitespace)
3. Chunk text using sentence-aware chunking
4. Generate normalized embeddings in batches
5. Index embeddings using FAISS (`IndexFlatIP`)
6. Retrieve Top-10 candidates via cosine similarity
7. Rerank candidates and select Top-3 using a CrossEncoder
8. Return structured results with scores and metadata

`IndexFlatIP` is used to support cosine similarity directly via inner product without post-processing.

---

## Understanding Scores

### `basic.py`

* **Similarity**: Relative score on a 0–1 scale derived from L2 distance
* **Distance**: Raw L2 distance (lower is more similar)

### `improved.py`

* **Initial Similarity**: Cosine similarity from normalized embeddings (0–1 range)
* **Rerank Score**: Raw CrossEncoder logit

  * Unbounded and possibly negative
  * Higher values indicate greater relevance
  * Only meaningful for ranking within a single query

---

## Best Practices

1. **Chunk Size**: 400–500 words

   * Too small: loses context
   * Too large: reduces retrieval precision

2. **Overlap**: 10–20% of chunk size

   * Preserves context at boundaries

3. **Top-K Strategy**

   * Retrieve many (e.g., 10–20)
   * Rerank and return few (e.g., 3–5)

4. **Normalization**

   * Required for cosine similarity with inner product indices

5. **Reranking**

   * Improves precision at the cost of latency
   * Best applied to a small candidate set

---

## Out of Scope (Intentional Simplifications)

This demonstration intentionally omits several production concerns:

* Persistent or disk-backed vector storage
* Incremental indexing or document updates
* Query rewriting or multi-hop retrieval
* Retrieval evaluation metrics (Recall@K, MRR, nDCG)
* Full answer generation with citations

These are excluded to keep the core mechanics of RAG clear and focused.

---

## Further Reading

* FAISS Documentation: [https://github.com/facebookresearch/faiss](https://github.com/facebookresearch/faiss)
* Sentence Transformers: [https://www.sbert.net/](https://www.sbert.net/)
* RAG Paper: [https://arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
* CrossEncoder vs BiEncoder: [https://www.sbert.net/examples/applications/cross-encoder/README.html](https://www.sbert.net/examples/applications/cross-encoder/README.html)

---

## License and Usage Notes

This repository is intended for educational use. No copyrighted text is distributed. The Harry Potter PDF is expected to be supplied locally by the user and is not included in the repository.
