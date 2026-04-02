# ==================== 核心概念 ====================
"""
【session_state 是什么？】
  Streamlit 的"内存"，页面刷新后变量会丢失，用 session_state 保存的变量刷新后还在

【chat_message 是什么？】
  role="user" → 消息显示在右边
  role="assistant" → 消息显示在左边

【write_stream 是什么？】
  流式输出，像打字机一样一点一点显示文字

【已知 Bug】
  第 28 行：res = st.chat_message("assistant").write_stream(res_stream)
  write_stream() 的返回值是 None，不是文字，AI 的回答没有真正保存到历史记录里

"""

# 1. 导入 Streamlit 库（用来做网页界面）
import streamlit as st
# 2. 导入时间库（虽然代码里没用到，但预留）
import time
# 3. 导入你写的 RAG 服务（智能问答核心）
from rag import RagService
# 4. 导入配置文件
import config_data as config

# ==================== 页面初始化 ====================

st.title("智能客服")              # 网页标题：显示"智能客服"
st.divider()                     # 分隔线：画一条横线

# ==================== 状态初始化 ====================

# 如果 session_state 里没有 "message"，就创建一个空的对话列表，并放入 AI 的开场白
if "message" not in st.session_state:
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮助你？"}
    ]

# 如果 session_state 里没有 "rag"，就创建一个 RAG 服务实例，避免每次输入都重新加载模型
if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

# ==================== 显示历史消息 ====================

# 遍历对话历史，在页面上显示所有消息（assistant 在左边，user 在右边）
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# ==================== 用户输入 ====================

prompt = st.chat_input("请输入问题：")  # 在页面最下方创建一个输入框

# 如果用户输入了问题
if prompt:
    st.chat_message("user").write(prompt)                                        # 在页面上显示用户的问题（右边）
    st.session_state["message"].append({"role": "user", "content": prompt})      # 把用户的问题存入历史记录

    # 显示"思考中"的加载动画
    with st.spinner("思考中..."):
        # 调用 RAG 服务，获取流式回答
        res_stream = st.session_state["rag"].chain.stream(
            {"input": prompt},
            config.session_config
        )

        # 把 AI 的回答显示在页面上（左边，打字机效果）
        res = st.chat_message("assistant").write_stream(res_stream)

        # 把 AI 的回答存入历史记录（⚠️ 这里有 bug，res 是 None）
        st.session_state["message"].append({"role": "assistant", "content": res})

        print(res)  # 打印到控制台（调试用）


