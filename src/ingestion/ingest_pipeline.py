# src/ingestion/ingest_pipeline.py
import os
from typing import List, Dict, Any
from src.ingestion.loader import load_document
from src.ingestion.chunker import MultilevelChunker
from src.storage.vector_store import VectorStore
from src.storage.metadata_store import MetadataStore
from src.llm.baian_client import BaiLianClient

async def ingest_file(file_path: str, config: Dict[str, Any]) -> str:
    """
    完整摄入流程：加载 → 多级切分 → 向量化 → 存入 Milvus + 元数据 DB
    返回 doc_id
    """
    # 1. 加载文档
    text = load_document(file_path)

    # 2. 初始化组件
    llm_client = BaiLianClient(config)
    chunker = MultilevelChunker(llm_client, config)
    vector_store = VectorStore(config)
    metadata_store = MetadataStore(config["storage"]["metadata_db_url"])

    # 3. 生成多级 chunks
    chunks = await chunker.process_document(text, file_path)

    if not chunks:
        raise ValueError("No valid chunks generated.")

    doc_id = chunks[0]["doc_id"]

    # 4. 批量生成 embedding
    texts_for_embedding = [c["text"] for c in chunks]
    embeddings = await llm_client.get_embedding(texts_for_embedding)

    # 5. 准备向量存储数据
    vector_docs = []
    for i, chunk in enumerate(chunks):
        vector_docs.append({
            "doc_id": chunk["doc_id"],
            "level": chunk["level"],
            "text": chunk["text"],
            "vector": embeddings[i]
        })

    # 6. 存入 Milvus
    vector_store.insert(vector_docs)

    # 7. 存入元数据（层级关系）
    metadata_store.save_chunks(chunks)

    return doc_id