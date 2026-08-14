from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from src.models.schemas import DocumentUploadResponse, KnowledgeBaseInfo
from src.services.document_service import DocumentService
from src.core.vectorstore import VectorStoreManager


router = APIRouter(prefix="/documents", tags=["文档管理"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    kb_id: str = Form("default"),
    strategy: str = Form("recursive"),
):
    """上传文档到指定知识库"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    
    file_content = await file.read()
    
    try:
        # 保存文件
        file_path = DocumentService.save_uploaded_file(file_content, file.filename, kb_id)
        
        # 处理文档
        chunk_count = DocumentService.process_document(file_path, kb_id, strategy)
        
        return DocumentUploadResponse(
            kb_id=kb_id,
            filename=file.filename,
            chunk_count=chunk_count,
            message=f"文档上传成功，共生成 {chunk_count} 个文本片段",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseInfo])
async def list_knowledge_bases():
    """列出所有知识库"""
    kb_list = VectorStoreManager().list_knowledge_bases()
    result = []
    for kb_id in kb_list:
        count = VectorStoreManager(kb_id).get_collection_count()
        result.append(KnowledgeBaseInfo(kb_id=kb_id, document_count=count))
    return result


@router.get("/{kb_id}/files")
async def list_files(kb_id: str):
    """列出知识库下的文件"""
    files = DocumentService.list_uploaded_files(kb_id)
    return {"kb_id": kb_id, "files": files}


@router.delete("/{kb_id}")
async def clear_knowledge_base(kb_id: str):
    """清空知识库"""
    try:
        DocumentService.clear_knowledge_base(kb_id)
        return {"message": f"知识库 {kb_id} 已清空"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"清空失败: {str(e)}")
