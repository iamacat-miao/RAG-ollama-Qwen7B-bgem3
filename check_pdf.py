from langchain_community.document_loaders.pdf import PyPDFLoader
path = r"C:\Users\there\Desktop\vue3中文官方文档.pdf"
loader = PyPDFLoader(path)
docs = loader.load()
print("总页数:", len(docs))
for i, d in enumerate(docs[:3]):
    print(f"第{i+1}页 长度:{len(d.page_content)}")
    print(repr(d.page_content[:200]))
    print("-" * 40)
