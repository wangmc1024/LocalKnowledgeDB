_embedding = None
_vector_store = None

def _get_embeddings()-> HuggingFaceEmbedding:
    global _embedding
    if _embedding is None:
        