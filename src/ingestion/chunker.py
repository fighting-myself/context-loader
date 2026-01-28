# src/ingestion/chunker.py
import os
import uuid
from typing import List, Dict, Any
from src.llm.baian_client import BaiLianClient
from src.utils.config_loader import load_config

class MultilevelChunker:
    def __init__(self, llm_client: BaiLianClient, config: Dict[str, Any]):
        self.llm = llm_client
        self.config = config
        self.min_levels = config["ingestion"]["min_levels"]
        self.max_levels = config["ingestion"]["max_levels"]

    async def process_document(self, text: str, source_file: str) -> List[Dict[str, Any]]:
        """
        输入原始文档文本，输出多级上下文对象列表（含 level 0 到 N）
        每个对象包含：doc_id, level, text, source_file
        """
        # Step 1: 调用 LLM 生成多级结构
        multilevel = await self.llm.generate_multilevel_context(
            text, min_levels=self.min_levels, max_levels=self.max_levels
        )

        doc_id = f"{os.path.basename(source_file).split('.')[0]}_{str(uuid.uuid4())[:8]}"

        chunks = []

        # Level 0: 全局摘要（非原文，但用于检索）
        level_0_summary = multilevel["level_0_summary"]
        chunks.append({
            "doc_id": doc_id,
            "level": 0,
            "text": level_0_summary,
            "source_file": source_file,
            "is_summary": True
        })

        # Level 1 ～ N: 原文片段（必须是原文！）
        levels_data = multilevel.get("levels", [])
        for item in levels_data:
            level = item["level"]
            raw_text = item["text"]
            # 安全校验：确保该文本确实出现在原文中（防止 LLM 幻觉）
            if raw_text.strip() and raw_text.strip() in text:
                chunks.append({
                    "doc_id": doc_id,
                    "level": level,
                    "text": raw_text,
                    "source_file": source_file,
                    "is_summary": False
                })
            else:
                # 若不在原文中，跳过或记录警告（生产环境可替换为最相似片段）
                print(f"Warning: Generated level-{level} text not found in original. Skipping.")
                continue

        return chunks