# src/ingestion/loader.py
import os
from typing import Optional
from unstructured.partition.auto import partition
from unstructured.documents.elements import NarrativeText, Title, Text

def load_document(file_path: str) -> str:
    """
    使用 unstructured 加载多种格式文档，返回纯文本（保留原始顺序）
    支持: .pdf, .docx, .txt, .html 等
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")

    elements = partition(filename=file_path)
    texts = []
    for el in elements:
        if isinstance(el, (NarrativeText, Title, Text)):
            texts.append(str(el))
    return "\n".join(texts)