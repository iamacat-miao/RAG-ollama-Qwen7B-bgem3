import os
from dotenv import load_dotenv
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
zhipu_key = os.getenv("ZHIPU_API_KEY")
CHROMA_DB_PATH = "./novel_chroma_db"
embedding = ZhipuAIEmbeddings(model="embedding-3", api_key=zhipu_key)

db = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embedding)
data = db.get()
print(f"向量库总分片数：{len(data['documents'])}")
# 打印前3段文本
for i, text in enumerate(data["documents"][:3]):
    print(f"\n【分片{i+1}】\n{text}")
# 打印第一条向量前20维
if data["embeddings"]:
    print("\n第一条文本向量前20位：")
    print(data["embeddings"][0][:20])
