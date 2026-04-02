from langchain_chroma import Chroma

import config_data as config

class VectorStoreService(object):
    """
    向量数据库服务
    """
    def __init__(self, embedding):
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name=config.collection_name ,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )
    
    def get_retriever(self):
        """返回向量检索器，方便加入chain"""
        return self.vector_store.as_retriever(search_kwargs={"k": 2})

if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings

    retriever = VectorStoreService(DashScopeEmbeddings(model = "text-embedding-v4")).get_retriever()
    result = retriever.invoke("我的体重180斤，尺码推荐")
    print(result)