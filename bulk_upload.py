import argparse
from pathlib import Path

from src.core.loader import SUPPORTED_EXTENSIONS
from src.core.splitter import TextSplitStrategy
from src.services.document_service import DocumentService


def bulk_upload(
    folder_path: str,
    kb_id: str = "default",
    strategy: str = TextSplitStrategy.RECURSIVE,
):
    folder = Path(folder_path)
    if not folder.exists():
        print(f"错误：文件夹不存在 {folder_path}")
        return

    if not folder.is_dir():
        print(f"错误：{folder_path} 不是文件夹")
        return

    # 查找所有支持的文件
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(folder.rglob(f"*{ext}"))

    if not files:
        print(f"未找到支持的文件，支持格式：{', '.join(SUPPORTED_EXTENSIONS)}")
        return

    print(f"发现 {len(files)} 个文件，开始上传到知识库 [{kb_id}]...")

    total_chunks = 0
    success = 0
    failed = 0

    for idx, file_path in enumerate(files, 1):
        relative_path = file_path.relative_to(folder)
        print(f"[{idx}/{len(files)}] 处理：{relative_path}", end=" ")

        try:
            with open(file_path, "rb") as f:
                file_content = f.read()

            saved_path = DocumentService.save_uploaded_file(
                file_content=file_content,
                filename=file_path.name,
                kb_id=kb_id
            )

            chunks = DocumentService.process_document(
                file_path=saved_path,
                kb_id=kb_id,
                strategy=strategy
            )

            total_chunks += chunks
            success += 1
            print(f"OK 分块 {chunks} 个")

        except Exception as e:
            failed += 1
            print(f"失败：{e}")

    print("\n=== 上传完成 ===")
    print(f"成功：{success} 个")
    print(f"失败：{failed} 个")
    print(f"总块数：{total_chunks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量上传文档到RAG知识库")
    parser.add_argument("folder", help="要上传的文件夹路径")
    parser.add_argument("--kb", default="default", help="知识库ID，默认 default")
    parser.add_argument(
        "--strategy",
        default=TextSplitStrategy.RECURSIVE,
        choices=[
            TextSplitStrategy.RECURSIVE,
            TextSplitStrategy.MARKDOWN,
            TextSplitStrategy.CHARACTER,
        ],
        help="分块策略",
    )

    args = parser.parse_args()
    bulk_upload(args.folder, args.kb, args.strategy)
