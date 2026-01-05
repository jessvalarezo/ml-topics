# pip install PyPDF2 faiss-cpu numpy sentence-transformers
"""
Basic RAG (Retrieval-Augmented Generation) Implementation

This script demonstrates a simple RAG pipeline:
1. Extract text from a PDF document
2. Split text into smaller chunks for processing
3. Generate vector embeddings for each chunk
4. Build a FAISS index for fast similarity search
5. Query the index to retrieve relevant chunks

RAG allows us to answer questions by finding relevant context from the document
rather than relying solely on the model's training data.
"""

import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------------------------------
# 1. Extract text from PDF
# -------------------------------
def extract_text_from_pdf(pdf_path):
    """
    Extracts all text content from a PDF file.
    
    Args:
        pdf_path (str): Path to the PDF file to extract text from
        
    Returns:
        str: Concatenated text from all pages, with newlines between pages
        
    Note:
        This is a simple extraction that doesn't preserve page boundaries
        or handle complex formatting. For production use, consider libraries
        like pdfplumber or pymupdf for better text extraction.
    """
    text = ""
    # Open PDF in binary read mode (required by PyPDF2)
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        # Iterate through all pages and extract text
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

# -------------------------------
# 2. Split text into chunks
# -------------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    """
    Splits text into smaller chunks with overlapping boundaries.
    
    Chunking is necessary because:
    - Language models have token limits
    - Smaller chunks improve retrieval precision
    - Overlap preserves context at chunk boundaries
    
    Args:
        text (str): The full text to chunk
        chunk_size (int): Target number of words per chunk (default: 500)
        overlap (int): Number of words to overlap between chunks (default: 50)
        
    Returns:
        list: List of text chunks as strings
        
    Example:
        With chunk_size=500 and overlap=50:
        - Chunk 1: words 0-500
        - Chunk 2: words 450-950 (starts 50 words before previous chunk ends)
        - Chunk 3: words 900-1400, etc.
    """
    # Split text into individual words
    words = text.split()
    
    # Handle edge case: empty or very short text
    if not words:
        return []
    
    chunks = []
    
    # Slide window through text with overlap
    # Step size is (chunk_size - overlap) to create overlapping chunks
    for i in range(0, len(words), chunk_size - overlap):
        # Extract chunk of specified size
        chunk = " ".join(words[i:i+chunk_size])
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
    return chunks

# -------------------------------
# 3. Generate embeddings with sentence-transformers
# -------------------------------
# Initialize the embedding model
# 'all-MiniLM-L6-v2' is a lightweight, fast model that produces 384-dimensional vectors
# It's a good balance between speed and quality for most use cases
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(texts):
    """
    Converts text chunks into numerical vector representations (embeddings).
    
    Embeddings capture semantic meaning - similar texts have similar vectors.
    This allows us to find relevant chunks using mathematical similarity.
    
    Args:
        texts (list): List of text strings to embed
        
    Returns:
        numpy.ndarray: Array of embeddings, shape (num_texts, embedding_dim)
        
    Note:
        - normalize_embeddings=True: Normalizes vectors to unit length
          This enables efficient cosine similarity computation
        - convert_to_numpy=True: Returns numpy array for FAISS compatibility
        - float32: FAISS requires float32 for optimal performance
    """
    return embedding_model.encode(
        texts, 
        convert_to_numpy=True, 
        normalize_embeddings=True
    ).astype("float32")

# -------------------------------
# 4. Create FAISS vector store
# -------------------------------
# FAISS (Facebook AI Similarity Search) is a library for efficient similarity search
# It allows us to quickly find the most similar vectors to a query vector

def build_index(chunks):
    """
    Builds a FAISS index from text chunks.
    
    Args:
        chunks (list): List of text chunks
        
    Returns:
        faiss.Index: FAISS index ready for searching
    """
    if not chunks:
        raise ValueError("Cannot build index from empty chunks list")
    
    # Generate embeddings for all text chunks
    # This creates a matrix where each row is a chunk's embedding vector
    embeddings = get_embeddings(chunks)
    
    # Get the dimension of our embeddings (384 for all-MiniLM-L6-v2)
    dimension = embeddings.shape[1]
    
    # Create a flat L2 (Euclidean distance) index
    # IndexFlatL2: Simple, exact search using L2 distance
    # - Pros: Simple, exact results, no training needed
    # - Cons: Slower for very large datasets (millions of vectors)
    # For normalized embeddings, L2 distance is equivalent to cosine distance
    index = faiss.IndexFlatL2(dimension)
    
    # Add all chunk embeddings to the index
    # Now we can search this index to find similar chunks
    index.add(embeddings)
    
    return index

# -------------------------------
# 5. Query & RAG
# -------------------------------
def rag_query(query, index, chunks, top_k=3):
    """
    Performs a RAG (Retrieval-Augmented Generation) query.
    
    RAG workflow:
    1. Convert the query to an embedding (same space as chunks)
    2. Search the FAISS index for most similar chunks
    3. Return the retrieved chunks with scores
    
    In a full RAG system, you would:
    4. Pass query + retrieved chunks to an LLM (e.g., GPT-4)
    5. LLM generates answer using the retrieved context
    
    Args:
        query (str): The user's question or search query
        index: FAISS index containing chunk embeddings
        chunks (list): List of text chunks
        top_k (int): Number of most relevant chunks to retrieve (default: 3)
        
    Returns:
        list: List of dictionaries, each containing:
            - "text": The chunk text
            - "distance": L2 distance (lower = more similar)
            - "similarity": Converted similarity score (0-1, higher = more similar)
        
    Note:
        This version returns structured results with scores.
        In production, you'd pass these to an LLM for answer generation.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    
    # Step 1: Convert query to embedding vector
    # This puts the query in the same vector space as our chunks
    query_emb = get_embeddings([query])
    
    # Step 2: Search the FAISS index for most similar chunks
    # Returns: distances (how far) and indices (which chunks)
    # L2 distance: lower = more similar (0 = identical)
    # We use top_k to get the k most similar chunks
    # Ensure top_k doesn't exceed number of chunks
    actual_top_k = min(top_k, len(chunks))
    distances, indices = index.search(query_emb, actual_top_k)
    
    # Step 3: Extract chunks with their scores
    # indices[0] because search returns results for each query (we have 1 query)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx >= len(chunks):
            continue
        
        # Convert L2 distance to similarity score (0-1 scale)
        # For normalized embeddings, max L2 distance is 2.0
        # Similarity = 1 - (distance / 2.0), clamped to [0, 1]
        similarity = max(0, min(1, 1 - (float(dist) / 2.0)))
        
        results.append({
            "text": chunks[idx],
            "distance": float(dist),
            "similarity": similarity
        })
    
    return results


# -------------------------------
# 6. Simple Answer Generation (Template-based)
# -------------------------------
def generate_answer(query, context):
    """
    Generates a simple answer from retrieved context using template-based approach.
    
    This is a basic implementation that:
    - Formats the context nicely
    - Provides a simple template response
    - Shows how retrieved context would be used
    
    In production, you'd use an LLM (like GPT-4) to generate more sophisticated answers.
    
    Args:
        query (str): The user's question
        context (str): Retrieved context chunks
        
    Returns:
        str: A formatted answer based on the context
    """
    # Simple template-based answer generation
    # This demonstrates the concept without requiring an LLM API
    answer = f"""Based on the retrieved context from the document:

{context}

The relevant information related to your question "{query}" is shown above. 
In a production system, an LLM would synthesize this information into a coherent answer."""
    
    return answer

# Example query (commented out for reference)
# query = "What ingredients are needed for Polyjuice Potion?"
# answer = rag_query(query)
# print("Top retrieved chunks:\n", answer)


# -------------------------------
# Example query
# -------------------------------
if __name__ == "__main__":
    # Load the PDF and extract all text
    pdf_path = "harry_potter.pdf"
    full_text = extract_text_from_pdf(pdf_path)
    
    # Create chunks from the extracted text
    chunks = chunk_text(full_text)
    print(f"Created {len(chunks)} chunks from PDF")
    
    # Build the FAISS index
    index = build_index(chunks)
    
    # Run a sample query to demonstrate the RAG system
    query = "Where is the cat sitting?"
    
    # Step 1: Retrieve relevant chunks with scores
    results = rag_query(query, index, chunks, top_k=3)
    
    # Step 2: Display results
    print("=" * 60)
    print("BASIC RAG SYSTEM - Query Results")
    print("=" * 60)
    print(f"\nQuery: {query}\n")
    print(f"Found {len(results)} result(s):\n")
    
    # Display each result with its score
    for i, result in enumerate(results, 1):
        print(f"Result {i} (similarity={result['similarity']:.3f}, distance={result['distance']:.3f}):")
        print("-" * 60)
        text_preview = result["text"][:500] + "..." if len(result["text"]) > 500 else result["text"]
        print(text_preview)
        print()
    
    # Step 3: Generate answer (basic template-based approach)
    # Concatenate chunks for the template answer
    context = "\n\n".join([r["text"] for r in results])
    answer = generate_answer(query, context)
    
    print("-" * 60)
    print("\nGenerated Answer:")
    print("-" * 60)
    print(answer)
    print("=" * 60)
