import chromadb
import os
from sentence_transformers import SentenceTransformer

_HERE = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_PATH = os.path.normpath(os.path.join(_HERE, "../kb/tasi113"))
EMBED_MODEL    = os.path.normpath(os.path.join(_HERE, "../../../models/Qwen3-Embedding-0.6B"))

TOP_K_RETRIEVAL = 1


class RAGRetriever:
    def __init__(self):
        self.retriever = SentenceTransformer(
            EMBED_MODEL, trust_remote_code=True)
        self.db_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        self.collection = self.db_client.get_collection(
            name="text2sql_knowledge_base")

    def retrieve_examples(self, question: str) -> tuple[str, str, list[dict]]:
        query = question

        query_vector = self.retriever.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=TOP_K_RETRIEVAL,
            include=["metadatas", "distances"],
        )

        retrieved = []
        retrieved_items = []
        seen = set()

        if results["metadatas"]:
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                sid = meta.get("source_id", "")
                if sid in seen:
                    continue
                seen.add(sid)

                if meta.get("question") and meta.get("sql"):
                    retrieved.append(
                        f"-- Example Question: {meta['question']}\n"
                        f"-- Example SQL: {meta['sql']}"
                    )
                    retrieved_items.append({
                        "question": meta["question"],
                        "sql": meta["sql"]
                    })

        if not retrieved:
            return "(No similar examples found)", query, []

        return "\n\n".join(retrieved), query, retrieved_items