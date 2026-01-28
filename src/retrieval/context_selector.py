# src/retrieval/context_selector.py
from typing import List, Dict, Any, Optional, Tuple
from src.llm.baian_client import BaiLianClient
from src.storage.vector_store import VectorStore
from src.storage.metadata_store import MetadataStore
from src.utils.config_loader import load_config

class ContextSelector:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm = BaiLianClient(config)
        self.vector_store = VectorStore(config)
        self.metadata_store = MetadataStore(config["storage"]["metadata_db_url"])
        self.top_k_docs = config["retrieval"]["top_k_docs"]

    async def retrieve_context(self, query: str) -> Optional[str]:
        """
        主入口：根据用户 query 返回最合适的上下文原文（或 None）
        注意：如果 LLM 判断需要上下文，即使未检索到，也应返回空字符串或占位符，
        而不是 None，以便主流程知道“需要上下文但缺失”。
        """
        # Step 1: 判断是否需要上下文
        need_context = await self.llm.should_use_context(query)
        #print(need_context)
        if not need_context:
            return None  # 确实不需要

        # Step 2: 需要上下文 → 必须进行检索
        try:
            query_embedding = (await self.llm.get_embedding([query]))[0]
            level0_results = self.vector_store.search_level0(
                vector=query_embedding,
                limit=self.top_k_docs
            )
        except Exception as e:
            print(f"[WARN] Embedding or search failed: {e}")
            level0_results = []

        # Step 3: 如果检索不到，返回空字符串（表示“需要但无内容”）
        if not level0_results:
            return ""  # ← 关键修改：不再是 None！

        # Step 4: 正常选择最优层级...
        best_context = None
        best_score = -1.0

        for doc in level0_results:
            doc_id = doc["doc_id"]
            score = doc["score"]

            all_levels = self.metadata_store.get_all_levels_for_doc(doc_id)
            if not all_levels:
                continue

            level_texts = [item["text"] for item in all_levels if item["level"] >= 0]
            if len(level_texts) < 2:
                continue

            selected_level = await self.llm.select_best_level(query, level_texts)
            if selected_level == 0:
                selected_level = 1

            selected_text = None
            for item in all_levels:
                if item["level"] == selected_level:
                    selected_text = item["text"]
                    break

            if selected_text and not self._get_chunk_meta(doc_id, selected_level).get("is_summary"):
                if score > best_score:
                    best_score = score
                    best_context = selected_text

        # 如果找到了，返回 best_context；否则返回空字符串
        return best_context if best_context is not None else ""

    def _get_chunk_meta(self, doc_id: str, level: int) -> Dict[str, Any]:
        """辅助：从元数据 DB 获取 chunk 是否为摘要"""
        # 简化：我们约定 level 0 是摘要，其他不是
        return {"is_summary": (level == 0)}