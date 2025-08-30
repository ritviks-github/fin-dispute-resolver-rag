import os

def load_embeddings_to_qdrant():
    import numpy as np
    import json
    from qdrant_client import QdrantClient
    from qdrant_client.models import VectorParams, Distance, PointStruct

    # Get absolute directory of this file
    base_dir = os.path.dirname(os.path.abspath(__file__))

    embeddings_path = os.path.join(base_dir, "chargeback_embeddings_local.npz")
    metadata_path = os.path.join(base_dir, "chargeback_metadata.json")

    embeddings = np.load(embeddings_path)["embeddings"]
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    print(f"Embeddings shape: {embeddings.shape}, Metadata entries: {len(metadata)}")

    client = QdrantClient(url="http://34.42.158.73:6333")
 
    collection_name = "chargeback_embeddings"

    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE)
    )

    points = [
        PointStruct(
            id=i,  # unique ID
            vector=embeddings[i].tolist(),  # convert NumPy to list
            payload=metadata[i]  # payload contains network, category, code, reason
        )
        for i in range(len(metadata))
    ]

    client.upsert(collection_name=collection_name, points=points)
    print(f"✅ Inserted {len(points)} embeddings into Qdrant!")
