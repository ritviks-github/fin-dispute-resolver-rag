import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load your expanded JSON (each record is one query)
with open("chargeback_metadata.json", "r", encoding="utf-8") as f:
    chargeback_data = json.load(f)

# 2. Prepare texts and metadata
texts = []
metadata = []
for item in chargeback_data:
    # Use the individual query for embedding
    texts.append(item["common_queries"])
    # Store other fields as metadata
    metadata.append({
        "network": item["network"],
        "category": item["category"],
        "code": item["code"],
        "code_description": item["code_description"],
        "common_queries": item["common_queries"]
    })

print(f"Total queries to embed: {len(texts)}")

# 3. Load embedding model
model = SentenceTransformer("intfloat/e5-small-v2")

# Generate embeddings (normalize to unit length for cosine similarity)
embeddings = model.encode(texts, normalize_embeddings=True).astype(np.float32)

# 4. Save embeddings and metadata locally
np.savez_compressed("chargeback_embeddings_local.npz", embeddings=embeddings)
with open("chargeback_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)

print("✅ Saved locally as:")
print(" - chargeback_embeddings_local.npz (embeddings)")
print(" - chargeback_metadata.json (metadata)")
