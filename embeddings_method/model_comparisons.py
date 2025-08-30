import json
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load chargeback data
with open("chargeback_data_complete.json", "r") as f:
    chargeback_data = json.load(f)

# Step 2: Prepare text chunks
chunks = []
for entry in chargeback_data:
    network = entry["network"]
    for item in entry["data"]:
        chunks.append(f"{network} | {item['category']} | {item['code']} | {item['code_description']}")

print(f"Total chunks: {len(chunks)}")

# Step 3: Sample queries
queries = [
    "I was charged twice for a hotel booking",
    "My card was used without my consent",
    "I canceled my subscription but was still charged",
    "I received a refund but was charged again",
]

# Step 4: Models to benchmark
models = [
    "intfloat/e5-small-v2",
    "intfloat/e5-base-v2",
    "all-mpnet-base-v2",
    "BAAI/bge-base-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "mixedbread-ai/mxbai-embed-large-v1",
    "WhereIsAI/UAE-Large-V1"
]

# Step 5: Run benchmark
for model_name in models:
    print(f"\n=== Testing model: {model_name} ===")
    model = SentenceTransformer(model_name)

    # For e5 models, prepend "query: " and "passage: " as required
    if "e5" in model_name:
        formatted_chunks = [f"passage: {text}" for text in chunks]
        formatted_queries = [f"query: {text}" for text in queries]
    else:
        formatted_chunks = chunks
        formatted_queries = queries

    # Time embedding
    start_time = time.time()
    chunk_embeddings = model.encode(formatted_chunks, normalize_embeddings=True)
    query_embeddings = model.encode(formatted_queries, normalize_embeddings=True)
    elapsed = time.time() - start_time
    print(f"Embedding time: {elapsed:.2f} sec for {len(chunks)} chunks + {len(queries)} queries")

    # Evaluate similarity for each query
    for i, query in enumerate(queries):
        sims = cosine_similarity([query_embeddings[i]], chunk_embeddings)[0]
        best_idx = np.argmax(sims)
        print(f"\n🔍 Query: {query}")
        print(f"✅ Top Match: {chunks[best_idx]}")
        print(f"🔢 Similarity Score: {sims[best_idx]:.4f}")



# intfloat/e5-small-v2 is the best among open source LLMs for generating embeddings
