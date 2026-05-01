import chromadb
from sentence_transformers import SentenceTransformer

VECTOR_DB_PATH = "../kb/tasi113_kb"
EMBED_MODEL = "../../../models/Qwen3-Embedding-0.6B"

SIMILARITY_THRESHOLD = 0.4
TOP_K_RETRIEVAL = 5


class RAGRetriever:
    def __init__(self):
        self.retriever = SentenceTransformer(
            EMBED_MODEL, trust_remote_code=True)
        self.db_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        self.collection = self.db_client.get_collection(
            name="text2sql_knowledge_base")

    def retrieve_examples(self, question: str) -> tuple[str, list[float]]:
        query = question

        query_vector = self.retriever.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=TOP_K_RETRIEVAL * 3,
            include=["metadatas", "distances"],
        )

        retrieved = []
        similarities = []
        seen = set()

        if results["metadatas"]:
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                similarity = 1 - dist

                if similarity < SIMILARITY_THRESHOLD:
                    continue

                sid = meta.get("source_id", "")
                if sid in seen:
                    continue
                seen.add(sid)

                if meta.get("question") and meta.get("sql"):
                    retrieved.append(
                        f"-- Question: {meta['question']}\n-- SQL: {meta['sql']}"
                    )
                    similarities.append(similarity)

                if len(retrieved) >= TOP_K_RETRIEVAL:
                    break

        if not retrieved:
            return "", []

        return "\n\n".join(retrieved), similarities
