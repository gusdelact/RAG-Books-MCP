"""
Despliega el RAG Books MCP v2 como HF Space (Gradio + mcp_server=True).

Diferencia con v1: NO sube chroma_db/. El Space descarga la base vectorial
del dataset publicado (`gusdelact/rag-esl-islp-chromadb` por default) en
la primera tool call.

Sube:
1. `hf-space/` (app.py + requirements.txt + README.md con YAML frontmatter).
2. `rag_books_mcp/` (paquete: tools, server, app, ingest).

Requisitos:
- HF_TOKEN (write).
- HF_USER (usuario / org).
- El dataset ya publicado (correr publish_chroma_dataset.py antes).

Uso:
    HF_USER=tu-usuario HF_TOKEN=hf_xxx \\
        uv run python deploy_to_hf_space.py

Opcional:
    SPACE_NAME=otro-nombre              (default: rag-books-mcp-v2)
    RAG_CHROMA_DATASET=user/repo        Se setea como secret del Space
    RAG_CHROMA_REVISION=v1.0            Idem
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi


REPO_ROOT = Path(__file__).resolve().parent
IGNORE_PATTERNS = ["__pycache__/*", "**/__pycache__/*", "*.pyc", "*.pyo", ".DS_Store"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-user", default=os.environ.get("HF_USER"))
    parser.add_argument(
        "--space-name",
        default=os.environ.get("SPACE_NAME", "rag-books-mcp-v2"),
    )
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--rag-chroma-dataset",
        default=os.environ.get("RAG_CHROMA_DATASET"),
        help="Repo del dataset ChromaDB. Si se pasa, se setea como variable del Space.",
    )
    parser.add_argument(
        "--rag-chroma-revision",
        default=os.environ.get("RAG_CHROMA_REVISION"),
        help="Revision del dataset (branch/tag/commit). Idem.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.hf_token:
        print("❌ Falta HF_TOKEN", file=sys.stderr)
        return 1
    if not args.hf_user:
        print("❌ Falta HF_USER", file=sys.stderr)
        return 1

    repo_id = f"{args.hf_user}/{args.space_name}"
    api = HfApi(token=args.hf_token)

    # 1. Crear Space
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )
    print(f"✅ Space verificado: https://huggingface.co/spaces/{repo_id}")

    # 2. Setear variables (no son secrets, se ven en la config del Space)
    if args.rag_chroma_dataset:
        api.add_space_variable(
            repo_id=repo_id,
            key="RAG_CHROMA_DATASET",
            value=args.rag_chroma_dataset,
        )
        print(f"   RAG_CHROMA_DATASET = {args.rag_chroma_dataset}")
    if args.rag_chroma_revision:
        api.add_space_variable(
            repo_id=repo_id,
            key="RAG_CHROMA_REVISION",
            value=args.rag_chroma_revision,
        )
        print(f"   RAG_CHROMA_REVISION = {args.rag_chroma_revision}")

    # 3. Subir hf-space/
    hf_space_dir = REPO_ROOT / "hf-space"
    print(f"📤 Subiendo {hf_space_dir}/ → raíz del Space …")
    api.upload_folder(
        folder_path=str(hf_space_dir),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE_PATTERNS,
    )

    # 4. Subir rag_books_mcp/
    pkg_dir = REPO_ROOT / "rag_books_mcp"
    print(f"📤 Subiendo {pkg_dir}/ → rag_books_mcp/ del Space …")
    api.upload_folder(
        folder_path=str(pkg_dir),
        path_in_repo="rag_books_mcp",
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE_PATTERNS,
    )

    print()
    print(f"✅ Deploy v2 completo: https://huggingface.co/spaces/{repo_id}")
    print(f"🔌 Endpoint MCP:       https://{args.hf_user}-{args.space_name}.hf.space/gradio_api/mcp/")
    print()
    print("La primera tool call descargará el dataset; las siguientes son cache hit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
