import numpy as np

data = np.load("chargeback_embeddings_local.npz")
print(data.files)  # Shows keys inside, e.g., ['embeddings']

embeddings = data["embeddings"]
print("Shape of embeddings:", embeddings.shape)
print("Example embedding vector (first 5 values):")
print(embeddings[0][:5])
