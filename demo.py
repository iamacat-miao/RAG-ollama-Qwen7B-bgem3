import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
# 新版正确路径
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_core.language_models.llms import LLM
from zhipuai import ZhipuAI as ZhipuAIClient
from typing import Optional, List, Any


# 自定义智谱AI LLM包装器
class ZhipuAILM(LLM):
    model: str = "glm-4"
    temperature: float = 0.1
    max_tokens: int = 2000
    api_key: Optional[str] = None
    
    @property
    def _llm_type(self) -> str:
        return "zhipuai"
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        client = ZhipuAIClient(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content



# 1. 加载环境变量
load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key:
    raise Exception("请在.env文件配置ZHIPU_API_KEY")

# ====================== 配置项（可自行修改） ======================
NOVEL_FILE_PATH = "./novel.txt"
CHROMA_DB_PATH = "./novel_chroma_db"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
RETRIEVE_TOP_K = 4
EMBED_MODEL = "embedding-3"  # 智谱嵌入
LLM_MODEL = "glm-4.6v"          # 智谱大模型
# =================================================================

# 2. 加载小说文本
def load_novel_docs(file_path):
    loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()

# 3. 文本分割
def split_novel_text(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "，"],
        length_function=len
    )
    return splitter.split_documents(docs)

# 4. 初始化智谱Embedding
embedding = ZhipuAIEmbeddings(
    model=EMBED_MODEL,
    api_key=api_key
)

# 5. 构建/加载向量数据库
def build_vector_store(split_docs):
    if os.path.exists(CHROMA_DB_PATH):
        db = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embedding)
        print("已加载现有小说向量库")
    else:
        db = Chroma.from_documents(
            documents=split_docs,
            embedding=embedding,
            persist_directory=CHROMA_DB_PATH
        )
        db.persist()
        print("小说向量库构建完成并持久化")
    return db

# 6. 初始化智谱GLM LLM
llm = ZhipuAILM(
    model=LLM_MODEL,
    api_key=api_key,
    temperature=0.1,
    max_tokens=2000
)

# 7. 小说问答提示词
novel_prompt_template = """
你是专业小说剧情问答助手，仅允许使用下方提供的小说原文片段回答用户问题，绝对不能编造不存在的剧情、人物、伏笔。
1. 如果参考片段完全没有对应信息，直接回复：【小说原文未提及该内容】
2. 回答时清晰引用对应的剧情段落，条理清晰，贴合小说文风
3. 禁止脑补、猜测、拓展小说外的设定

【小说参考原文片段】
{context}

用户提问：{question}
你的回答：
"""
PROMPT = PromptTemplate(
    template=novel_prompt_template,
    input_variables=["context", "question"]
)

# 8. 组装RAG问答链路
def create_rag_chain(vector_db):
    retriever = vector_db.as_retriever(search_kwargs={"k": RETRIEVE_TOP_K})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    return qa_chain

# 9. 主交互逻辑
if __name__ == "__main__":
    docs = load_novel_docs(NOVEL_FILE_PATH)
    split_text = split_novel_text(docs)
    vector_db = build_vector_store(split_text)
    rag_chain = create_rag_chain(vector_db)

    print("===== 小说剧情问答RAG（智谱GLM）启动完成，输入exit退出 =====")
    while True:
        user_q = input("\n请输入小说相关问题：")
        if user_q.strip().lower() == "exit":
            print("程序退出")
            break
        res = rag_chain.invoke({"query": user_q})
        print("\n===== AI剧情回答 =====")
        print(res["result"])
        print("\n===== 引用小说原文片段 =====")
        for idx, src in enumerate(res["source_documents"]):
            print(f"片段{idx+1}：{src.page_content[:300]}...")
