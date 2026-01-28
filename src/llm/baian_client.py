# src/llm/baian_client.py
import dashscope
import os
import json
from typing import List, Dict, Any, AsyncGenerator

class BaiLianClient:
    def __init__(self, config: Dict[str, Any]):
        self.api_key = config["llm"]["baian_api_key"]
        self.model = config["llm"]["model_name"]
        self.embedding_model = config["llm"]["embedding_model"]
        # 设置 API Key（SDK 必须）
        dashscope.api_key = self.api_key

    async def _call_model_stream(self, prompt: str, model: str = None) -> AsyncGenerator[str, None]:
        """
        使用 dashscope SDK 实现流式调用
        """
        model = model or self.model
        messages = [{"role": "user", "content": prompt}]

        try:
            # 同步调用（dashscope 不支持 async，需用 asyncio.to_thread）
            responses = dashscope.Generation.call(
                model=model,
                messages=messages,
                result_format='message',
                stream=True,
                incremental_output=True  # ← 关键：启用增量输出
            )

            last_content = ""
            for response in responses:
                if response.status_code == 200:
                    content = response.output.choices[0].message.content
                    # 计算增量部分
                    if content.startswith(last_content):
                        delta = content[len(last_content):]
                        if delta:
                            yield delta
                        last_content = content
                    else:
                        # fallback: 全量覆盖（理论上不会发生）
                        yield content
                        last_content = content
                else:
                    raise Exception(f"DashScope error: {response.code} - {response.message}")
        except Exception as e:
            yield f"[LLM Error: {str(e)}]"

    # 非流式方法保持不变（可继续用 SDK）
    async def _call_model(self, prompt: str, model: str = None) -> str:
        model = model or self.model
        response = dashscope.Generation.call(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            result_format='message'
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content.strip()
        else:
            raise Exception(f"DashScope error: {response.code} - {response.message}")

    async def generate_multilevel_context(self, text: str, min_levels: int = 3, max_levels: int = 8) -> Dict[str, Any]:
        prompt = f"""
你是一个专业文档结构分析师。请将以下文档按语义层次递归分解为{min_levels}到{max_levels}个层级。
要求：
1. Level 0 必须是整篇文档的简洁大纲（不超过200字）。
2. Level 1 到 Level N 必须是原文的连续文本片段（不能改写！必须是原文！）。
3. 第k层的内容必须完整包含第k-1层的所有信息（即深层包含浅层）。
4. 层级数由你根据文档复杂度决定，但必须在[{min_levels}, {max_levels}]之间。
5. 输出严格为JSON格式，不要任何额外文字。

输出格式：
{{
  "level_0_summary": "整篇摘要",
  "levels": [
    {{"level": 1, "text": "原文片段1"}},
    {{"level": 2, "text": "原文片段2（包含片段1）"}},
    ...
  ]
}}

文档内容如下：
{text[:10000]}  # 截断防超长
"""
        response = await self._call_model(prompt)
        try:
            # 百炼可能返回带 ```json 的 markdown，需清理
            clean_resp = response.strip()
            if clean_resp.startswith("```json"):
                clean_resp = clean_resp[7:-3]
            return json.loads(clean_resp)
        except Exception as e:
            raise ValueError(f"Failed to parse LLM output as JSON: {response}. Error: {e}")

    async def get_embedding(self, texts: List[str]) -> List[List[float]]:
        """
        使用 DashScope 官方 SDK 获取文本嵌入向量
        """
        try:
            response = dashscope.TextEmbedding.call(
                model=self.embedding_model,
                input=texts
            )
            if response.status_code == 200:
                # response 是类 dict 对象，用 [] 访问
                embeddings = []
                for item in response["output"]["embeddings"]:
                    embeddings.append(item["embedding"])  # item 也是 dict
                return embeddings
            else:
                raise Exception(f"Embedding failed: {response.code} - {response.message}")
        except Exception as e:
            raise Exception(f"Embedding error: {str(e)}")

    async def should_use_context(self, query: str) -> bool:
        prompt = f"""
仅凭你的内部知识能否准确、完整地回答以下问题？如果能，请只回答“NO_CONTEXT”；如果不能（例如需要特定文档、数据、上下文），请只回答“NEED_CONTEXT”。

示例1：
用户提问：介绍下爱数的刘民杰
若基于你的能力，回复是：公开资料中关于“爱数的刘民杰”的详细信息较为有限。你需要将这种模棱两可的回复视为需要上下文补充知识，请只回答“NEED_CONTEXT”。
示例2：
用户提问：介绍下爱数
若基于你的能力，回复是：爱数是一家xx公司。这种请只回答“NO_CONTEXT”。

问题：{query}
"""
        response = await self._call_model(prompt)        
        return "NEED_CONTEXT" in response

    async def select_best_level(self, query: str, level_summaries: List[str]) -> int:
        summary_text = "\n".join([f"Level {i}: {s}" for i, s in enumerate(level_summaries)])
        prompt = f"""
用户问题：{query}

以下是某文档的多级摘要结构（Level 0 是全文大纲，Level 1+ 是逐层细化的原文片段）：
{summary_text}

请选择最合适的层级编号（返回一个整数），使得该层级的原文既能准确回答问题，又不过度冗余（即最小充分上下文）。
只返回数字，不要任何其他文字。
"""
        response = await self._call_model(prompt)
        try:
            return int(response.strip())
        except:
            return len(level_summaries) - 1  # fallback to deepest