
md5_path = "./md5.text"

# Chroma
collection_name = "rag"
persist_directory = "./chroma_db"


# spliter
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", ",", ".", "?", "。", "，", "？",""," "]
max_split_char_number = 1000      # 文本分割的阈值，超过这个阈值则进行分割

# 配置项

# session 配置（固定写法，session_id = 用户的唯一标识）
session_config = {
    "configurable": {
        "session_id": "user_001"  # 不同用户用不同 session_id，历史分开管理
    }
}

