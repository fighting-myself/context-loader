# main.py
import os
import tempfile
import shutil
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any
import asyncio
import json

from src.utils.config_loader import load_config
from src.ingestion.ingest_pipeline import ingest_file
from src.retrieval.context_selector import ContextSelector
from src.llm.baian_client import BaiLianClient

# 全局配置（启动时加载一次）
CONFIG = load_config()

app = FastAPI(title="Context-Loader API", version="1.0")

# 允许前端跨域（方便 Streamlit 调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 临时目录用于保存上传文件
UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/ingest", summary="摄入文档并构建多级上下文")
async def ingest_document(file: UploadFile = File(...)) -> Dict[str, str]:
    """
    上传一个文档（PDF/DOCX/TXT等），系统将：
    - 提取文本
    - 调用百炼生成多级上下文（0级摘要 + 1～N级原文）
    - 存入 Milvus 和元数据 DB
    返回 doc_id
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    # 保存上传文件到临时位置
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        doc_id = await ingest_file(file_path, CONFIG)
        return {"doc_id": doc_id, "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # 清理临时文件（可选：保留用于审计）
        if os.path.exists(file_path):
            os.remove(file_path)


@app.post("/query", summary="智能问答（自动决定是否使用上下文）")
async def answer_query(query: str = Form(...)) -> Dict[str, Any]:
    """
    输入用户问题，系统将：
    1. 判断是否需要外部上下文
    2. 若需要，则检索最相关文档的最优层级上下文
    3. 调用 LLM 生成答案
    返回：{"answer": "...", "used_context": true/false, "context_snippet": "..."}
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm = BaiLianClient(CONFIG)
    selector = ContextSelector(CONFIG)

    # Step 1: 尝试获取最小充分上下文
    context = await selector.retrieve_context(query)

    # Step 2: 构造最终 prompt
    if context is None:
        #print('context is none')
        # LLM 判断：不需要上下文
        final_prompt = query
        used_context = False
    elif context == "":
        #print('context is empty')
        # LLM 判断：需要上下文，但未找到
        final_prompt = f"""你被要求基于外部文档回答以下问题，但未找到任何相关上下文。
    请明确告知用户“知识库中未找到相关资料，基于模型自身能力回复”。

    问题：
    {query}
    """
        used_context = True  # 仍标记为“使用了上下文机制”
    else:
        #print('context is find')
        # 找到了上下文
        final_prompt = f"""请基于以下上下文准确回答问题。请说明“根据知识库找到的相关内容和模型能力综合给出回复”。

    上下文：
    {context}

    问题：
    {query}
    """
        used_context = True

    # Step 3: 调用 LLM 生成答案
    try:
        answer = await llm._call_model(final_prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")

    # 返回结果（含调试信息）
    result = {
        "answer": answer,
        "used_context": used_context
    }
    if used_context:
        # 返回上下文前200字符作为 snippet（避免泄露全文）
        result["context_snippet"] = context[:200] + ("..." if len(context) > 200 else "")

    return result

@app.post("/query-stream", summary="智能问答（流式输出）")
async def answer_query_stream(query: str = Form(...)):
    """
    流式问答接口，返回 text/event-stream
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm = BaiLianClient(CONFIG)
    selector = ContextSelector(CONFIG)

    # 获取上下文（非流式，因为检索是离散的）
    context = await selector.retrieve_context(query)

    # 构造 prompt（同之前逻辑）
    if context is None:
        final_prompt = query
        used_context = False
    elif context == "":
        final_prompt = f"""你被要求基于外部文档回答以下问题，但未找到任何相关上下文。
请明确告知用户“知识库中未找到相关资料，基于模型自身能力回复”。

问题：
{query}
"""
        used_context = True
    else:
        final_prompt = f"""请基于以下上下文准确回答问题。请说明“根据知识库找到的相关内容和模型能力综合给出回复”。

上下文：
{context}

问题：
{query}
"""
        used_context = True

    # 返回流式响应
    async def event_generator():
        try:
            async for token in llm._call_model_stream(final_prompt):
                # 按照 SSE 格式发送
                yield f"data: {json.dumps({'token': token, 'type': 'content'})}\n\n"
            
            # 发送结束信号
            yield f"data: {json.dumps({'token': '', 'type': 'end', 'used_context': used_context})}\n\n"
        except Exception as e:
            error_msg = f"LLM stream failed: {str(e)}"
            yield f"data: {json.dumps({'token': error_msg, 'type': 'error'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "context-loader"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=CONFIG["app"]["host"], port=CONFIG["app"]["port"])