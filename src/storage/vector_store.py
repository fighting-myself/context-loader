# src/storage/vector_store.py
from pymilvus import MilvusClient
from typing import List, Dict, Any
from src.utils.config_loader import load_config

class VectorStore:
    def __init__(self, config: Dict[str, Any]):
        self.collection_name = config["vector_db"]["collection_name"]
        uri = config["vector_db"]["uri"]
        token = config["vector_db"]["token"]
        self.client = MilvusClient(uri=uri, token=token)
        self.dim = config["vector_db"]["dim"]
        self._ensure_collection()

    def _ensure_collection(self):
        if not self.client.has_collection(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=self.dim,
                metric_type="COSINE",
                auto_id=True
            )

    def insert(self, documents: List[Dict[str, Any]]) -> List[int]:
        # documents: [{"doc_id": "...", "level": int, "text": "...", "vector": [...]}]
        data = []
        for doc in documents:
            data.append({
                "doc_id": doc["doc_id"],
                "level": doc["level"],
                "text": doc["text"],
                "vector": doc["vector"]
            })
        return self.client.insert(collection_name=self.collection_name, data=data)

    def search_by_vector(self, vector: List[float], filter_expr: str = "", limit: int = 5) -> List[Dict[str, Any]]:
        results = self.client.search(
            collection_name=self.collection_name,
            data=[vector],
            filter=filter_expr,
            limit=limit,
            output_fields=["doc_id", "level", "text"]
        )
        hits = results[0]
        return [
            {
                "doc_id": hit["entity"]["doc_id"],
                "level": hit["entity"]["level"],
                "text": hit["entity"]["text"],
                "score": hit["distance"]
            }
            for hit in hits
        ]

    def search_level0(self, vector: List[float], limit: int = 3) -> List[Dict[str, Any]]:
        return self.search_by_vector(vector, filter_expr='level == 0', limit=limit)