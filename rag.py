"""
╔══════════════════════════════════════════════════════════════════╗
║              RAG 服务模块（完整版）— 注释版                      ║
╚══════════════════════════════════════════════════════════════════╝

【整体流程】
用户提问 → 检索向量库 → 拼接参考资料 → 拼接历史记录 → 构造提示词 → AI回答

【核心知识点速查】

① RunnableWithMessageHistory
   作用：给 Chain 添加"记忆"功能，自动管理对话历史
   参数：input_messages_key（用户输入的键名）、history_messages_key（历史的键名）

② MessagesPlaceholder
   作用：提示词模板中的"占位符"，运行时被历史记录替换
   位置：让对话历史插入到提示词的某个位置

③ RunnableLambda
   作用：把普通函数包装成 Runnable 对象，加入 LCEL 链
   用法：RunnableLambda(函数名)

④ LCEL 链的数据流向
   {"input": ..., "context": ...} → 格式转换 → prompt → model → 输出

⑤ format_document()
   作用：把 List[Document] 转成提示词用的字符串

⑥ format_for_retriever()
   作用：从复杂输入中提取"检索词"

⑦ format_for_prompt_template()
   作用：重组输入格式，适配 prompt_template 的变量名
"""

from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from file_history_store import get_history


# ================================================================
#  ★ RAG 服务类（核心）
# ================================================================

class RagService(object):
    """
    【类】RagService
    【知识点】向量检索 + RAG + 对话历史 完整串联
    【作用】封装 RAG 的完整流程：检索 → 组装提示词 → AI回答（带记忆）
    """

    def __init__(self):
        """初始化：创建向量服务、提示词模板、大模型、Chain"""

        # ── 第1步：初始化向量服务 ──────────────────────────
        self.vertor_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model="text-embedding-v4")  # 嵌入模型
        )

        # ── 第2步：构造提示词模板 ───────────────────────────
        """
        【知识点】MessagesPlaceholder — 让历史记录插入到提示词中
        【作用】{history} 这个占位符，会被对话历史替换
        """
        self.prompt_template = ChatPromptTemplate.from_messages([
            # system 第1条：设定 AI 行为
            ("system",
             "以我提供的已知参考资料为主。"
             "简洁和专业的回答用户问题：{context}。"),

            # system 第2条：提示有历史记录
            ("system",
             "并且我提供用户的对话历史记录，如下："),

            # ★ 关键：MessagesPlaceholder 占位符
            # 运行时这里会被 {history} 的值替换
            # variable_name="history" 要和后面的 history_messages_key 对应
            MessagesPlaceholder(variable_name="history"),

            # user：用户提问
            ("user", "请回答用户提问： {input}")
        ])

        # ── 第3步：初始化大模型 ──────────────────────────────
        self.chat_model = ChatTongyi(
            model="qwen3-max"  # 通义千问旗舰版
        )

        # ── 第4步：构建 Chain ────────────────────────────────
        self.chain = self.__get_chain()

    def __get_chain(self, session_id: str = "default"):
        """
        构建完整的 LCEL 链
        包含：检索 → 格式转换 → 提示词 → 模型 → 输出
        """

        # ── 获取检索器 ──────────────────────────────────────
        retriever = self.vertor_service.get_retriever()

        # ── 定义辅助函数 ────────────────────────────────────

        def format_document(docs: list[Document]):
            """
            【函数】把 List[Document] 转成字符串
            【输入】List[Document]（检索结果）
            【输出】字符串，如 "[内容1\n内容2\n]"
            """
            if not docs:  # 如果没有检索到结果
                return "无参考资料"

            prompt_text = "["
            for doc in docs:
                prompt_text += doc.page_content + "\n"  # 拼接每条内容
            prompt_text += "]"
            return prompt_text

        def print_prompt(prompt):
            """调试用：打印提示词"""
            print("=" * 20)
            print(prompt)
            print("=" * 20)
            return prompt

        def format_for_retriever(value: dict):
            """
            【函数】从输入中提取"检索词"
            【输入】{"input": "用户问题", ...}
            【输出】"用户问题"（字符串）

            为什么需要这个？
            Chain 传入的输入是 {"input": "问题", "context": ...}
            但 retriever 只接受字符串（问题本身）
            所以要提取出 "问题" 这个字符串传给 retriever
            """
            return value["input"]

        def format_for_prompt_template(value: dict):
            """
            【函数】重组输入格式，适配 prompt_template 的变量名
            【输入】{"input": {"input": "...", "history": "..."}, "context": "..."}
            【输出】{"input": "...", "history": "...", "context": "..."}

            为什么需要这个？
            上一步的输出格式是 {"input": {"input": ..., "history": ...}, "context": ...}
            但 prompt_template 需要的是 {"input": ..., "history": ..., "context": ...}
            所以要重组格式！
            """
            new_value = {}
            new_value["input"] = value["input"]["input"]  # 提取嵌套的 input
            new_value["history"] = value["input"]["history"]  # 提取嵌套的 history
            new_value["context"] = value["context"]  # 保留 context
            return new_value

        # ── 构建 LCEL 链 ────────────────────────────────────

        """
        【LCEL 链详解】

        整体结构：
        {
            "input": RunnablePassthrough(),           ← 用户输入透传
            "context": RunnableLambda(...) | retriever | format_document  ← 检索结果
        }
        | RunnableLambda(format_for_prompt_template)  ← 格式转换
        | self.prompt_template                      ← 构造提示词
        | print_prompt                              ← 打印调试
        | self.chat_model                           ← AI回答
        | StrOutputParser()                         ← 解析输出

        数据流向：
        1. {"input": "针织毛衣如何保养？"}
        2. dict 构造：
           - "input" = "针织毛衣如何保养？"（透传）
           - "context" = "检索结果字符串"（检索 + 格式化）
        3. format_for_prompt_template 重组：
           {"input": "针织毛衣如何保养？", "history": "历史记录", "context": "检索结果"}
        4. prompt_template 生成完整提示词
        5. model 输出 AI 回复
        6. StrOutputParser 转成字符串
        """
        chain = (
                {
                    # "input" 键：用户输入透传（不处理，直接往后传）
                    "input": RunnablePassthrough(),

                    # "context" 键：检索流程
                    # format_for_retriever 提取问题 → retriever 检索 → format_document 格式化
                    "context": (
                            RunnableLambda(format_for_retriever)  # 提取 "input" 的值
                            | retriever  # 执行检索
                            | format_document  # 格式化检索结果
                    )
                }
                # 格式转换：适配 prompt_template 的输入格式
                | RunnableLambda(format_for_prompt_template)
                # 生成完整提示词
                | self.prompt_template
                # 打印调试
                | print_prompt
                # 调用大模型
                | self.chat_model
                # 解析输出为字符串
                | StrOutputParser()
        )

        # ── 添加历史记录功能 ────────────────────────────────

        """
        【知识点】RunnableWithMessageHistory — 给链添加记忆功能
        【作用】自动管理对话历史，每次调用都会把本次输入/输出存入历史

        参数说明：
        - chain：基础链
        - get_history：获取历史的函数（从 file_history_store 导入）
        - input_messages_key="input"：用户当前输入的键名
        - history_messages_key="history"：历史记录的键名

        为什么需要这个？
        AI 回答时需要知道"之前聊过什么"
        这个类会自动把每次的输入/输出存入历史，
        下次调用时自动把历史传给链
        """
        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,  # 获取历史的函数
            input_messages_key="input",  # 当前输入的键名
            history_messages_key="history"  # 历史记录的键名
        )

        return conversation_chain


# ================================================================
#  ★ 测试入口
# ================================================================

if __name__ == '__main__':
    # session 配置（固定写法，session_id = 用户的唯一标识）
    session_config = {
        "configurable": {
            "session_id": "user_001"  # 不同用户用不同 session_id，历史分开管理
        }
    }

    # 调用 RAG 服务
    res = RagService().chain.invoke(
        {"input": "针织毛衣如何保养？"},  # 用户提问
        session_config  # session 配置
    )
    print(res)  # 打印 AI 回复
