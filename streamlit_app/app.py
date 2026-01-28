# streamlit_app/app.py
import streamlit as st
import requests
import json
import os

# 配置
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Context-Loader 智能问答平台",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Context-Loader：最小上下文 RAG 引擎")
st.markdown("""
本系统通过多级上下文切分与动态选择，确保 LLM 回答时仅使用**最小且充分**的上下文，
从而提升准确性、降低 Token 消耗。
""")

# ====== 侧边栏：文档摄入 ======
st.sidebar.header("📥 文档摄入")
uploaded_file = st.sidebar.file_uploader("上传文档（PDF/DOCX/TXT）", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    with st.sidebar:
        with st.spinner("正在处理文档..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post(f"{API_BASE_URL}/ingest", files=files, timeout=120)
                if response.status_code == 200:
                    doc_id = response.json()["doc_id"]
                    st.success(f"✅ 摄入成功！文档 ID: `{doc_id}`")
                else:
                    st.error(f"❌ 摄入失败: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"❌ 请求失败: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.info("支持格式：PDF、Word、纯文本")

# ====== 主界面：问答 ======
st.subheader("💬 智能问答（流式输出）")
user_query = st.text_input("请输入您的问题：", placeholder="例如：AI在医疗诊断中的准确率是多少？")

if st.button("获取答案", type="primary") and user_query.strip():
    answer_placeholder = st.empty()
    context_info_placeholder = st.empty()

    full_answer = ""
    used_context = False
    buffer = ""  # 用于拼接不完整的 data: 行

    try:
        with requests.post(
            f"{API_BASE_URL}/query-stream",
            data={"query": user_query.strip()},
            stream=True,
            timeout=600
        ) as response:
            if response.status_code != 200:
                st.error(f"❌ 后端返回错误: {response.status_code}")
                st.code(response.text)
                st.stop()

            for line in response.iter_lines():
                if line:
                    decoded = line.decode('utf-8').strip()
                    if decoded == "[DONE]":
                        break

                    if decoded.startswith("data:"):
                        # 提取 JSON 字符串
                        json_str = decoded[6:].strip()
                        if json_str:
                            # 尝试解析，若失败则追加到 buffer
                            try:
                                data = json.loads(json_str)
                                msg_type = data.get("type")

                                if msg_type == "content":
                                    token = data["token"]
                                    full_answer += token
                                    answer_placeholder.write(f"💡 **回答如下：**\n\n{full_answer}")

                                elif msg_type == "end":
                                    used_context = data.get("used_context", False)
                                    break
                                elif msg_type == "error":
                                    error_msg = data.get("token", "未知错误")
                                    st.error(f"❌ 流式生成出错: {error_msg}")
                                    st.stop()
                            except json.JSONDecodeError:
                                # 如果 JSON 解析失败，可能是分片，先缓存
                                buffer += json_str
                                # 尝试合并
                                try:
                                    combined = buffer.strip()
                                    if combined:
                                        data = json.loads(combined)
                                        msg_type = data.get("type")
                                        if msg_type == "content":
                                            token = data["token"]
                                            full_answer += token
                                            answer_placeholder.write(f"💡 **回答如下：**\n\n{full_answer}")
                                        elif msg_type == "end":
                                            used_context = data.get("used_context", False)
                                            break
                                        buffer = ""
                                except:
                                    continue  # 忽略无效片段
                    else:
                        # 非 data: 行，忽略
                        pass

        # 流结束后，显示上下文信息
        if used_context:
            context_info_placeholder.info("📌 使用了外部上下文（最小充分片段）")
        else:
            context_info_placeholder.info("🧠 无需上下文，基于模型内部知识回答")

    except Exception as e:
        st.error(f"❌ 发生错误: {str(e)}")

# ====== 底部说明 ======
st.markdown("---")
st.caption("© 2026 Context-Loader | 基于阿里百炼 + Zilliz Milvus | 企业级最小上下文 RAG 引擎")