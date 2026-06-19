# src.infer.rag_models.py

import os
import logging
import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

BASE_CHATBOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_CHATBOT_DIR))

VECTOR_DB_PATH = os.path.join(BASE_CHATBOT_DIR, "knowledge_base/tasi113_knowledge_base")
EMBED_MODEL = os.path.join(ROOT_DIR, "models/Qwen3-Embedding-0.6B")

SIMILARITY_THRESHOLD = 0.8
N_CANDIDATES = 5

_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model...")
        _embedding_model = SentenceTransformer(
            EMBED_MODEL,
            trust_remote_code=True
        )
    return _embedding_model

class RAGRetriever:
    def __init__(self):
        try:
            self.retriever = get_embedding_model()
            self.db_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
            self.collection = self.db_client.get_collection(
                name="text2sql_knowledge_base"
            )
        except Exception as e:
            raise RuntimeError(f"Gagal init RAG: {e}")

    def retrieve(self, question: str, evidence: str = "") -> list[dict]:
        try:
            query = f"{question} {evidence}".strip()

            query_vector = self.retriever.encode(
                [query],
                normalize_embeddings=True
            ).tolist()

            raw_results = self.collection.query(
                query_embeddings=query_vector,
                n_results=N_CANDIDATES * 3,
                include=["metadatas", "distances"]
            )

            if not raw_results.get("metadatas"):
                return []

            seen = set()
            results = []

            for meta, dist in zip(
                raw_results["metadatas"][0],
                raw_results["distances"][0]
            ):
                similarity = 1 - dist

                if similarity < SIMILARITY_THRESHOLD:
                    continue

                sid = meta.get("source_id", "")
                if sid in seen:
                    continue
                seen.add(sid)

                if meta.get("question") and meta.get("sql"):
                    results.append({
                        "question": meta.get("question"),
                        "sql": meta.get("sql"),
                        "evidence": meta.get("evidence"),
                        "similarity": similarity
                    })

                if len(results) >= N_CANDIDATES:
                    break

            return results

        except Exception as e:
            logger.error(f"RAG error: {e}")
            return []