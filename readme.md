# Context-Loader

一个基于多级上下文切分与动态选择的 RAG 引擎，旨在为 LLM 提供 **最小且充分** 的上下文，以提高回答准确性和降低 Token 消耗。

---

## ✨ 特性

- **智能多级上下文切分**：利用 LLM 将文档递归分解为多个层级（0 级摘要 + 1～N 级原文片段），实现语义化组织。
- **动态上下文选择**：根据用户问题自动判断是否需要外部上下文，并检索最合适的层级片段。
- **流式问答支持**：提供 SSE 流式输出接口，提升交互体验。
- **多格式文档支持**：支持 PDF、DOCX、TXT 等多种格式的文档解析。
- **向量化检索**：集成 Zilliz Cloud（Milvus）进行高效向量相似度检索。
- **模块化设计**：代码结构清晰，易于扩展和维护。

---

## 🚀 快速开始

### 1. 环境准备
```bash
git clone https://github.com/fighting-myself/context-loader.git
cd context-loader
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置密钥
编辑 config.yaml，填写你的阿里百炼 API Key 和 Zilliz Cloud 连接信息。

### 4. 启动后端服务
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

### 5. 启动前端界面（Streamlit）
streamlit run app.py --server.address=127.0.0.1 --server.port=6006 --server.headless=True

## 📖 使用方法
通过前端界面  
1、访问 http://127.0.0.1:6006  
2、在侧边栏上传文档（PDF/DOCX/TXT），系统会自动进行多级切分并存入Milvus知识库。  
3、在主界面输入问题，点击"获取答案"，系统将自动检索最小充分上下文并流式输出回答。  

---

## 🔧 核心机制

1. 多级切分  
Level 0：整篇文档的简洁摘要（用于初步检索）。  
Level 1～N：原文逐层细化的连续片段（深层包含浅层内容）。  
切分由 LLM 驱动，确保语义连贯和层级包含关系。  
3. 智能上下文选择  
是否需要上下文：LLM 判断问题是否需要外部知识。  
检索最相关文档：基于 Level 0 摘要进行向量检索。  
选择最优层级：LLM 根据问题从候选文档的多级片段中选择最匹配且最简洁的层级。  
合成答案：将选中的上下文与问题一起发送给 LLM 生成最终回答。  
