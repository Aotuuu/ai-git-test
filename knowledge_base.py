"""
╔══════════════════════════════════════════════════════════════════╗
║              知识库服务模块（完整版）— 注释版                     ║
╚══════════════════════════════════════════════════════════════════╝

【整体流程】
上传文本 → 计算 MD5 → 检查是否已存在 →
  ├── 已存在 → 跳过
  └── 不存在 → 分割文本 → 存入 Chroma → 记录 MD5

【核心知识点速查】

① hashlib.md5()
   作用：计算内容的"指纹"（MD5 值）
   特点：相同内容 = 相同 MD5，内容变了 = MD5 也变
   用途：判断内容是否重复

② os.makedirs(exist_ok=True)
   作用：创建文件夹
   exist_ok=True：文件夹已存在不报错

③ Chroma()
   作用：向量数据库，把文字转成向量存储
   特点：本地持久化，程序重启数据还在

④ RecursiveCharacterTextSplitter
   作用：文本分割器，把长文本切成小块
   参数：chunk_size（每块大小）、chunk_overlap（重叠字数）

⑤ .split_text(文本)
   作用：执行分割，返回字符串列表
   返回：List[str]

⑥ .add_texts(texts, metadatas)
   作用：把字符串列表存入向量库
   参数：texts=字符串列表，metadatas=每个字符串的元数据

⑦ datetime.now().strftime("%Y-%m-%d %H:%M:%S")
   作用：获取当前时间，格式化成字符串
"""

import os
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime


# ================================================================
#  ★ MD5 工具函数（去重用）
# ================================================================

"""
【函数】check_md5
【知识点】os.path.exists() 判断文件是否存在 + 文件读取
【作用】检查内容的 MD5 是否已记录过，防止重复导入
【参数】md5_str：要检查的 MD5 字符串
【返回】True=已存在（跳过），False=不存在（可以导入）
"""
def check_md5(md5_str: str):
    if not os.path.exists(config.md5_path):  # 判断 MD5 记录文件是否存在
        open(config.md5_path, 'w', encoding='utf-8').close()  # 不存在则创建空文件
        return False  # 文件都没有，肯定没处理过
    for line in open(config.md5_path, 'r', encoding='utf-8').readlines():  # 逐行读取文件
        line = line.strip()
        if line.strip() == md5_str:  # .strip() 去掉换行符，然后比对
            return True  # 找到匹配，说明已处理过
    return False  # 遍历完没找到，说明未处理


"""
【函数】save_md5
【知识点】文件追加写入（'a' 模式）
【作用】把已处理内容的 MD5 记录到文件，供下次检查用
【参数】md5_str：要保存的 MD5 字符串
"""
def save_md5(md5_str: str):
    with open(config.md5_path, 'a', encoding='utf-8') as f:  # 'a' = append 追加模式
        f.write(md5_str + '\n')  # 写入 MD5 + 换行符（方便下次逐行读取）


"""
【函数】get_string_md5
【知识点】hashlib.md5() 计算哈希值
【作用】把任意字符串转成 32 位 MD5 指纹
【参数】input_str：要计算的字符串，encoding：编码（默认 utf-8）
【返回】32 位十六进制字符串，如 "d41d8cd98f00b204e9800998ecf8427e"
"""
def get_string_md5(input_str: str, encoding='utf-8'):
    str_bytes = input_str.encode(encoding=encoding)  # 字符串 → 字节（MD5 只能处理字节）
    md5_obj = hashlib.md5()  # 创建 MD5 对象
    md5_obj.update(str_bytes)  # 传入要计算的字节内容
    hex = md5_obj.hexdigest()  # 返回 32 位十六进制 MD5 字符串
    return  hex


# ================================================================
#  ★ 知识库服务类（核心）
# ================================================================

"""
【类】KnowledgeBaseService
【知识点】Chroma 向量库 + RecursiveCharacterTextSplitter 文本分割
【作用】知识库服务，提供文本向量化存储功能
【方法】upload_by_str：上传文本到向量库
"""
class KnowledgeBaseService(object):

    """
    【方法】__init__
    【知识点】os.makedirs() 创建文件夹 + Chroma 初始化 + 分割器初始化
    【作用】初始化向量数据库和文本分割器
    """
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)  # 创建存储文件夹，exist_ok=True 如果存在就跳过

        self.chroma = Chroma(  # 初始化 Chroma 向量数据库
            collection_name = config.collection_name,  # 向量库"表名"（区分不同数据集）
            embedding_function = DashScopeEmbeddings(model="text-embedding-v4"), # 嵌入模型：把文字转成向量
            persist_directory=config.persist_directory,  # 本地存储路径（数据会持久化）
        )

        self.spliter = RecursiveCharacterTextSplitter(  # 初始化文本分割器
            chunk_size=config.chunk_size,  # 每段最大字符数（超过就切）
            chunk_overlap=config.chunk_overlap,  # 段之间重叠字符数（保证上下文连贯）
            separators=config.separators,  # 分割符号列表（优先从段落切，再从句号切...）
            length_function=len,  # 用 Python 内置 len() 计算长度
        )

    """
    【方法】upload_by_str
    【知识点】MD5 去重 + split_text() 分割 + add_texts() 存入向量库
    【作用】将文本存入向量库，自动去重、分割、存储
    【参数】data：文本内容，filename：文件名（记录来源）
    【返回】操作结果提示
    """
    def upload_by_str(self, data: str, filename):

        md5_hex = get_string_md5(data)  # 计算内容的 MD5 指纹（用于去重判断）

        if check_md5(md5_hex):  # 检查这个 MD5 是否已记录过
            return "[跳过]内容已经存在知识库中"# 已存在则跳过，不重复导入

        if len(data) > config.max_split_char_number:  # 判断内容是否超过分割阈值
            knowledge_chunks = self.spliter.split_text(data)  # 超过则分割，返回字符串列表
        else:
            knowledge_chunks = [data]  # 没超过则不分割，直接放列表里

        metadata = {  # 构造元数据（记录这条数据的来源信息）
            "source": filename,  # 来源文件名
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),  # 当前时间
            "operator": "小杨",  # 操作人
        }

        self.chroma.add_texts(  # 存入向量库
            knowledge_chunks,  # 文本列表 List[str]
            metadatas = [metadata for _ in knowledge_chunks]  # 每个 chunk 配相同的元数据（列表推导式）
        )

        save_md5(md5_hex)  # 记录 MD5 到文件，防止下次重复导入

        return "[成功]内容已经保存到向量库中"  # 返回成功提示


# ================================================================
#  ★ 测试入口
# ================================================================

if __name__ == '__main__':
    service = KnowledgeBaseService()  # 创建知识库服务实例
    r = service.upload_by_str("周杰伦", "testfile")  # 测试：上传文本"周杰伦"
    print(r)  # 打印结果：[成功]内容已经保存到向量库中
