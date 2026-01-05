# pip install PyPDF2 faiss-cpu numpy sentence-transformers

"""
Improved RAG (Retrieval-Augmented Generation) Implementation

This is an enhanced version with several improvements over basic.py:
1. Page metadata tracking for better source attribution
2. Sentence-aware chunking (preserves sentence boundaries)
3. Batched embedding generation for efficiency
4. Cosine similarity search (more appropriate for normalized embeddings)
5. Optional reranking with CrossEncoder for higher precision

Key improvements:
- Better text preprocessing (handles hyphenation, whitespace)
- More intelligent chunking that respects sentence boundaries
- Two-stage retrieval: initial search + reranking for better results
- Page tracking for citations and source references
"""

import re
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# -------------------------------
# 1. Extract text from PDF (with page metadata)
# -------------------------------
def extract_text_from_pdf(pdf_path):
    """
    Extracts text from PDF while preserving page information.
    
    This is an improvement over basic.py because:
    - Tracks which page each chunk comes from (useful for citations)
    - Handles hyphenation issues (words split across lines)
    - Normalizes whitespace for cleaner text
    - Skips empty pages
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        list: List of dictionaries, each containing:
            - "page": Physical page position (1-indexed, sequential)
            - "text": Extracted and cleaned text from that page
            
    Note:
        Page numbers represent physical page positions in the PDF file (1st page, 2nd page, etc.),
        NOT the printed page numbers shown in the PDF (which may be Roman numerals, chapter numbers, etc.).
        For example, if the PDF has pages labeled "i", "ii", "iii", "1", "2", etc., the code will
        number them as 1, 2, 3, 4, 5, etc. based on their physical order in the file.
    """
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            # Skip pages with no text (e.g., images, blank pages)
            if not text:
                continue
            
            # Fix hyphenation: PDFs often split words with hyphens across lines
            # e.g., "hap-\npy" becomes "happy"
            text = text.replace("-\n", "")
            
            # Normalize whitespace: collapse multiple spaces/newlines into single spaces
            # This makes the text cleaner and more consistent
            text = " ".join(text.split())
            
            # Store page number (1-indexed physical position, not printed page number) and text
            pages.append({
                "page": i + 1,  # Physical page position in PDF file
                "text": text
            })
    return pages


# -------------------------------
# 2. Sentence-aware chunking
# -------------------------------
def chunk_text(pages, chunk_size=400, overlap=50):
    """
    Splits text into chunks while preserving sentence boundaries.
    
    This is better than basic.py's word-based chunking because:
    - Never splits sentences in the middle (better semantic coherence)
    - Maintains natural language structure
    - Still respects chunk size limits
    - Preserves page metadata for source tracking
    
    Args:
        pages (list): List of page dictionaries from extract_text_from_pdf()
        chunk_size (int): Target number of words per chunk (default: 400)
        overlap (int): Number of words to overlap between chunks (default: 50)
        
    Returns:
        list: List of chunk dictionaries, each containing:
            - "text": The chunk text
            - "page": Source page number
    """
    chunks = []

    # Process each page separately to maintain page boundaries
    for page in pages:
        # Split text into sentences using regex
        # (?<=[.!?]) is a positive lookbehind that matches after sentence endings
        # \s+ matches the whitespace after the sentence
        # This preserves the sentence endings in the split
        sentences = re.split(r'(?<=[.!?])\s+', page["text"])
        
        # Track current chunk being built
        current_words = []
        current_len = 0

        # Process sentences one at a time
        for sentence in sentences:
            words = sentence.split()
            
            # If adding this sentence would exceed chunk size, save current chunk
            if current_len + len(words) > chunk_size:
                chunks.append({
                    "text": " ".join(current_words),
                    "page": page["page"]
                })
                # Start new chunk with overlap from previous chunk
                # Keep last 'overlap' words for context continuity
                current_words = current_words[-overlap:] if overlap > 0 else []
                current_len = len(current_words)

            # Add sentence to current chunk
            current_words.extend(words)
            current_len += len(words)

        # Don't forget the last chunk if there are remaining words
        if current_words:
            chunks.append({
                "text": " ".join(current_words),
                "page": page["page"]
            })

    return chunks


# -------------------------------
# 3. Embeddings (batched + normalized)
# -------------------------------
# Initialize the embedding model
# Same model as basic.py for consistency, but with batched processing
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embeddings(texts, batch_size=64):
    """
    Generates embeddings for texts using batched processing.
    
    Batching improves efficiency by:
    - Processing multiple texts at once (GPU/CPU parallelization)
    - Reducing overhead from model loading/initialization
    - Better memory utilization
    
    Args:
        texts (list): List of text strings to embed
        batch_size (int): Number of texts to process at once (default: 64)
                         Adjust based on available memory and model size
        
    Returns:
        numpy.ndarray: Array of embeddings, shape (num_texts, embedding_dim)
        
    Note:
        - normalize_embeddings=True: Normalizes to unit vectors for cosine similarity
        - float32: Required by FAISS for optimal performance
    """
    all_embeddings = []
    
    # Process texts in batches to avoid memory issues and improve speed
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # Encode batch: converts text to numerical vectors
        emb = embedding_model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True  # Unit vectors for cosine similarity
        )
        all_embeddings.append(emb)
    
    # Stack all batches into a single array
    return np.vstack(all_embeddings).astype("float32")


# -------------------------------
# 4. Build FAISS index (cosine similarity)
# -------------------------------
def build_faiss_index(chunks):
    """
    Builds a FAISS index optimized for cosine similarity search.
    
    This uses IndexFlatIP (Inner Product) instead of IndexFlatL2 because:
    - With normalized embeddings, inner product = cosine similarity
    - IndexFlatIP is slightly more efficient for normalized vectors
    - Cosine similarity is more appropriate for semantic similarity
    
    Args:
        chunks (list): List of chunk dictionaries with "text" field
        
    Returns:
        tuple: (index, embeddings)
            - index: FAISS index ready for searching
            - embeddings: The embedding vectors (useful for debugging/analysis)
    """
    # Extract just the text from chunks
    texts = [c["text"] for c in chunks]
    
    # Generate embeddings for all chunks
    embeddings = get_embeddings(texts)

    # Get embedding dimension (384 for all-MiniLM-L6-v2)
    dim = embeddings.shape[1]
    
    # IndexFlatIP = Inner Product (dot product)
    # For normalized vectors, inner product equals cosine similarity
    # This is more semantically appropriate than L2 distance
    index = faiss.IndexFlatIP(dim)
    
    # Add all embeddings to the index
    index.add(embeddings)

    return index, embeddings


# -------------------------------
# 5. Retrieval
# -------------------------------
def retrieve(query, index, chunks, top_k=10):
    """
    Retrieves the top-k most similar chunks for a query.
    
    This is the first stage of a two-stage retrieval system:
    1. Fast approximate search (this function)
    2. Precise reranking (rerank function, optional)
    
    Args:
        query (str): The search query/question
        index: FAISS index containing chunk embeddings
        chunks (list): List of chunk dictionaries
        top_k (int): Number of chunks to retrieve (default: 10)
                    We retrieve more than needed for reranking stage
        
    Returns:
        list: List of result dictionaries, each containing:
            - "score": Similarity score (higher = more similar)
            - "text": The chunk text
            - "page": Source page number
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    
    if not chunks:
        return []
    
    # Convert query to embedding
    query_emb = get_embeddings([query])
    
    # Search index for top_k most similar chunks
    # Returns: scores (similarity scores) and indices (chunk positions)
    # Note: IndexFlatIP returns inner product (cosine similarity for normalized vectors)
    # Values range from -1 (dissimilar) to 1 (similar)
    # Ensure top_k doesn't exceed number of chunks
    actual_top_k = min(top_k, len(chunks))
    scores, indices = index.search(query_emb, actual_top_k)

    results = []
    # Process each result
    for score, idx in zip(scores[0], indices[0]):
        # Skip invalid indices (shouldn't happen with IndexFlatIP, but safety check)
        if idx == -1 or idx >= len(chunks):
            continue
        
        # Convert inner product (cosine similarity) to a 0-1 scale for easier interpretation
        # cosine ranges from -1 to 1, so (cosine + 1) / 2 gives us 0 to 1
        # where 1 = most similar, 0 = most dissimilar
        normalized_score = (float(score) + 1) / 2
        
        # Store result with score, text, and page number
        results.append({
            "score": normalized_score,  # Normalized similarity (0-1 scale, higher = more similar)
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"]  # For source attribution
        })

    return results


# -------------------------------
# 6. Optional reranking (high precision)
# -------------------------------
# CrossEncoder is a more powerful but slower model for reranking
# It processes query+document pairs together, allowing for deeper understanding
# This is a two-stage retrieval approach:
# 1. Fast retrieval (retrieve function) - gets many candidates quickly
# 2. Precise reranking (this function) - finds the best matches from candidates

# Lazy initialization of reranker (only load when needed)
_reranker = None

def get_reranker():
    """Lazy load the reranker model to avoid loading if not used."""
    global _reranker
    if _reranker is None:
        # ms-marco: Trained on Microsoft's MS MARCO dataset (web search relevance)
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

def rerank(query, docs, top_k=3):
    """
    Reranks retrieved documents using a CrossEncoder for higher precision.
    
    Why reranking?
    - Initial retrieval uses BiEncoder (query and docs encoded separately)
    - CrossEncoder sees query+doc together, making better relevance judgments
    - More accurate but slower, so we use it only on top candidates
    
    Args:
        query (str): The search query
        docs (list): List of document dictionaries from retrieve()
        top_k (int): Number of top documents to return after reranking (default: 3)
        
    Returns:
        list: Top-k reranked documents, sorted by rerank_score (highest first)
              Each doc now has an additional "rerank_score" field
    """
    if not docs:
        return []
    
    # Create query-document pairs for the CrossEncoder
    # CrossEncoder needs both query and document together
    pairs = [(query, d["text"]) for d in docs]
    
    # Get relevance scores from CrossEncoder
    # Note: CrossEncoder returns raw logits (unbounded scores)
    # - Higher scores = more relevant to the query
    # - Scores can be negative or positive, and the range varies by model
    # - For ms-marco models, scores typically range from ~-10 to ~10
    # - The relative ordering matters more than absolute values
    reranker = get_reranker()
    scores = reranker.predict(pairs)

    # Add rerank scores to each document
    for doc, score in zip(docs, scores):
        doc["rerank_score"] = float(score)

    # Sort by rerank score (descending) and return top_k
    docs = sorted(docs, key=lambda x: x["rerank_score"], reverse=True)
    return docs[:top_k]


# -------------------------------
# 7. End-to-end RAG query
# -------------------------------
def rag_query(query, index, chunks, use_rerank=True):
    """
    Complete RAG query pipeline: retrieval + optional reranking.
    
    This function orchestrates the full retrieval process:
    1. Fast retrieval: Get top-10 candidates using vector similarity
    2. Optional reranking: Refine to top-3 using CrossEncoder
    3. Return results with scores and metadata
    
    Args:
        query (str): The user's question or search query
        index: FAISS index containing chunk embeddings
        chunks (list): List of chunk dictionaries
        use_rerank (bool): Whether to use reranking (default: True)
                          Set to False for faster but less precise results
        
    Returns:
        list: List of result dictionaries, sorted by relevance
              Each contains: "score", "text", "page", and optionally "rerank_score"
              
    Note:
        In a production system, you would pass these results to an LLM
        along with the query to generate a final answer.
    """
    # Stage 1: Fast retrieval - get many candidates (top_k=10)
    docs = retrieve(query, index, chunks, top_k=10)
    
    # Stage 2: Optional reranking - refine to best matches (top_k=3)
    if use_rerank:
        docs = rerank(query, docs, top_k=3)
    
    return docs


# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    # Step 1: Load and extract text from PDF
    pdf_path = "harry_potter.pdf"
    pages = extract_text_from_pdf(pdf_path)
    
    # Step 2: Split into chunks (sentence-aware, with page tracking)
    chunks = chunk_text(pages)
    
    # Step 3: Build the search index
    # This is the most time-consuming step, but only needs to be done once
    # In production, you'd save/load this index to avoid rebuilding
    index, _ = build_faiss_index(chunks)

    # Step 4: Query the system
    query = "Where is the cat sitting?"
    results = rag_query(query, index, chunks)

    # Step 5: Display results
    if not results:
        print("No results found for the query.")
    else:
        print("\n" + "=" * 60)
        print("IMPROVED RAG SYSTEM - Query Results")
        print("=" * 60)
        print(f"\nQuery: {query}\n")
        print(f"Found {len(results)} result(s):\n")
        
        for i, r in enumerate(results, 1):
            # Show page number and relevance scores
            # Display both initial similarity score and rerank score if available
            initial_score = r.get('score', 0)
            rerank_score = r.get('rerank_score')
            
            if rerank_score is not None:
                # Show both scores: initial similarity (0-1) and rerank score (raw logit)
                print(f"Result {i} (page {r['page']}):")
                print(f"  Initial similarity: {initial_score:.3f} (0-1 scale, higher = more similar)")
                print(f"  Rerank score: {rerank_score:.3f} (raw logit, higher = more relevant)")
            else:
                # Only initial similarity score available
                print(f"Result {i} (page {r['page']}, similarity={initial_score:.3f}):")
                print("  (0-1 scale, higher = more similar)")
            
            print("-" * 60)
            # Print full chunk text (what would be sent to an LLM)
            print(r["text"])
            print()
