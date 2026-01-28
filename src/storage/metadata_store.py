# src/storage/metadata_store.py
from sqlalchemy import create_engine, Column, Integer, String, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from typing import List, Dict, Any
import os

Base = declarative_base()

class ContextChunk(Base):
    __tablename__ = "context_chunks"
    id = Column(Integer, primary_key=True, index=True)
    doc_id = Column(String, index=True)
    level = Column(Integer, index=True)
    text = Column(Text)
    parent_id = Column(Integer, ForeignKey('context_chunks.id'), nullable=True)
    source_file = Column(String)
    page_range = Column(String, nullable=True)

class MetadataStore:
    def __init__(self, db_url: str):
        os.makedirs(os.path.dirname(db_url.replace("sqlite:///", "")), exist_ok=True)
        self.engine = create_engine(db_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def save_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        db = self.SessionLocal()
        try:
            # 先插入所有 chunk 获取 ID
            db_chunks = []
            for chunk in chunks:
                db_chunk = ContextChunk(
                    doc_id=chunk["doc_id"],
                    level=chunk["level"],
                    text=chunk["text"],
                    source_file=chunk.get("source_file", ""),
                    page_range=chunk.get("page_range", "")
                )
                db.add(db_chunk)
                db_chunks.append(db_chunk)
            db.commit()

            # 再建立父子关系（简单按 level 关联）
            level_map = {}
            for c in db_chunks:
                if c.level not in level_map:
                    level_map[c.level] = []
                level_map[c.level].append(c)

            for level in sorted(level_map.keys()):
                if level == 0:
                    continue
                parents = level_map.get(level - 1, [])
                if parents:
                    for child in level_map[level]:
                        child.parent_id = parents[0].id  # 简化：只连第一个父节点
            db.commit()
        finally:
            db.close()

    def get_all_levels_for_doc(self, doc_id: str) -> List[Dict[str, Any]]:
        db = self.SessionLocal()
        try:
            chunks = db.query(ContextChunk).filter(ContextChunk.doc_id == doc_id).order_by(ContextChunk.level).all()
            return [
                {
                    "level": c.level,
                    "text": c.text,
                    "id": c.id
                }
                for c in chunks
            ]
        finally:
            db.close()