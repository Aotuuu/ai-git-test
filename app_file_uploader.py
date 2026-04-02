"""
╔══════════════════════════════════════════════════════════════════╗
║           Streamlit 文件上传 Web 服务 — 注释版                   ║
╚══════════════════════════════════════════════════════════════════╝

【核心知识点速查】

① st.title()          → 页面大标题
② st.subheader()      → 二级标题
③ st.write()          → 输出文字/数据（万能输出）
④ st.file_uploader()  → 文件上传组件，返回 UploadedFile 对象

【UploadedFile 对象属性】
  .name          → 文件名（字符串）
  .type          → 文件 MIME 类型（如 "text/plain"）
  .size          → 文件大小（字节 Bytes）
  .read()   → 获取文件内容（返回 bytes 字节数组）

【运行方式】
  streamlit run 文件名.py

【安装依赖】
  pip install streamlit
"""

import streamlit as st
from knowledge_base import KnowledgeBaseService
import time

# 页面大标题
st.title("知识库更新服务")

# ── 文件上传组件 ─────────────────────────────────────────────
uploader_file = st.file_uploader(
    "请上传TXT文件",           # 组件提示文字
    type=['txt'],              # 限制只能上传 txt 格式（可改成 ['pdf','csv'] 等）
    accept_multiple_files=False,  # False=只允许传1个；True=可传多个
)

# 创建知识库服务实例
# session_state就是一个字典
if "service"  not in st.session_state:
    st.session_state['service'] = KnowledgeBaseService()


# ── 上传成功后处理 ───────────────────────────────────────────
# 未上传时 uploader_file 为 None，上传后才执行以下逻辑
if uploader_file is not None:

    # 提取文件基本信息
    file_name = uploader_file.name           # 文件名，如 "python基础.txt"
    file_type = uploader_file.type           # MIME类型，如 "text/plain"
    file_size = uploader_file.size / 1024    # 字节 → KB（除以1024）

    # 展示文件信息
    st.subheader(f"文件名: {file_name}")
    st.write(f"格式：{file_type} | 大小：{file_size:.2f} KB")

    # 读取文件内容
    # read() 返回 bytes（字节数组）
    # .decode('utf-8') 把字节转成字符串（中文文件必须指定 utf-8）
    text = uploader_file.read().decode('utf-8')

    # 在页面上展示文件内容
    st.write(text)

    with st.spinner("载入知识库中..."):   # 在spinner内的代码执行过程中，会有一个加载动画
        time.sleep(1)
        result = st.session_state['service'].upload_by_str(text, file_name)
        st.write(result)