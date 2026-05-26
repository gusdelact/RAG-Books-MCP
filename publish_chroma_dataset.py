"""
Publica la base ChromaDB local como dataset en HF Hub.

Qué hace:
1. Copia `chroma_db/` a un staging temporal.
2. **Elimina del staging las colecciones marcadas como `local_only=True`**
   (por ejemplo, R4DS por su licencia CC BY-NC-ND 3.0). El índice local queda
   intacto; solo se filtra lo que se sube al Hub.
3. Crea (o reusa) el repo dataset `<HF_USER>/<DATASET_NAME>`.
4. Sube el staging filtrado.
5. Sube `DATA_CARD.md` como `README.md` del dataset.

Requisitos:
- HF_TOKEN con permisos write.
- HF_USER (usuario / org en HF).
- Carpeta `chroma_db/` existente y reciente.

Uso:
    HF_USER=tu-usuario HF_TOKEN=hf_xxx \\
        uv run python publish_chroma_dataset.py

Opcional:
    DATASET_NAME=otro-nombre   (default: rag-esl-islp-chromadb)
    --private                  (default: público)
    --revision-tag v1.0        (crea un tag además del commit en main)
    --no-filter-local-only     (sube TODO; usar solo para datasets privados
                                en los que la licencia ND lo permita)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


REPO_ROOT = Path(__file__).resolve().parent
IGNORE_PATTERNS = ["__pycache__/*", "**/__pycache__/*", "*.pyc", "*.pyo", ".DS_Store"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hf-user",
        default=os.environ.get("HF_USER"),
        help="Usuario u organización HF (env: HF_USER).",
    )
    parser.add_argument(
        "--dataset-name",
        default=os.environ.get("DATASET_NAME", "rag-esl-islp-chromadb"),
        help="Slug del dataset (default: rag-esl-islp-chromadb).",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Token con permisos write (env: HF_TOKEN).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=REPO_ROOT / "chroma_db",
        help="Carpeta local con la base ChromaDB a publicar.",
    )
    parser.add_argument(
        "--data-card",
        type=Path,
        default=REPO_ROOT / "DATA_CARD.md",
        help="Ruta al DATA_CARD.md (se sube como README.md del dataset).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Crea el dataset como privado (default: público).",
    )
    parser.add_argument(
        "--revision-tag",
        default=None,
        help="Si se especifica, crea un tag git adicional en HF tras subir.",
    )
    parser.add_argument(
        "--no-filter-local-only",
        action="store_true",
        help=(
            "NO eliminar las colecciones local_only del staging antes de subir. "
            "Solo úsalo si el dataset es privado y la licencia lo permite."
        ),
    )
    return parser.parse_args()


def _local_only_collections() -> list[str]:
    """Lee BOOKS_CONFIG de ingest.py y devuelve los nombres de colecciones
    marcadas como local_only=True."""
    try:
        from rag_books_mcp.ingest import BOOKS_CONFIG  # type: ignore
    except Exception as exc:
        print(f"⚠️  No se pudo importar BOOKS_CONFIG ({exc}); no se filtrará nada.", file=sys.stderr)
        return []
    return [
        cfg["collection"]
        for cfg in BOOKS_CONFIG.values()
        if cfg.get("local_only")
    ]


def _stage_chroma_db(src: Path, drop_collections: list[str]) -> Path:
    """Copia src a una carpeta temporal y elimina las colecciones local_only.

    Retorna la ruta al staging. El llamador es responsable de borrarla.
    """
    staging = Path(tempfile.mkdtemp(prefix="rag_chroma_publish_"))
    print(f"📁 Staging temporal: {staging}", file=sys.stderr)

    # Copia recursiva del chroma_db. dirs_exist_ok evita drama si staging
    # ya existe por algún motivo (no debería).
    shutil.copytree(src, staging, dirs_exist_ok=True)

    if not drop_collections:
        return staging

    # Eliminar colecciones del staging usando el cliente Chroma. Esto borra
    # tanto las filas en sqlite como los archivos del segmento HNSW.
    import chromadb  # import perezoso para no pagar el costo si no hay filtros

    client = chromadb.PersistentClient(path=str(staging))
    existing = {c.name for c in client.list_collections()}
    for name in drop_collections:
        if name in existing:
            client.delete_collection(name)
            print(f"  🗑️  Eliminada del staging: {name}", file=sys.stderr)
        else:
            print(f"  (no estaba en el staging: {name})", file=sys.stderr)

    return staging


def main() -> int:
    args = parse_args()

    if not args.hf_token:
        print("❌ Falta HF_TOKEN", file=sys.stderr)
        return 1
    if not args.hf_user:
        print("❌ Falta HF_USER", file=sys.stderr)
        return 1
    if not args.chroma_dir.is_dir():
        print(
            f"❌ No existe {args.chroma_dir}. "
            "Ejecuta primero: uv run python -m rag_books_mcp.ingest --books-dir <ebook>",
            file=sys.stderr,
        )
        return 1

    # 1. Stage + filtrado de colecciones local_only
    drop = [] if args.no_filter_local_only else _local_only_collections()
    if drop:
        print(f"🔒 Colecciones local_only excluidas del dataset HF: {', '.join(drop)}")
    elif args.no_filter_local_only:
        print("⚠️  Filtro desactivado (--no-filter-local-only). Subiendo TODO.")

    staging = _stage_chroma_db(args.chroma_dir, drop)

    try:
        repo_id = f"{args.hf_user}/{args.dataset_name}"
        api = HfApi(token=args.hf_token)

        # 2. Crear dataset (idempotente)
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        )
        print(f"✅ Dataset verificado: https://huggingface.co/datasets/{repo_id}")

        # 3. Subir staging
        print(f"📤 Subiendo {staging}/ → raíz del dataset (puede tardar) …")
        api.upload_folder(
            folder_path=str(staging),
            path_in_repo="",
            repo_id=repo_id,
            repo_type="dataset",
            ignore_patterns=IGNORE_PATTERNS,
            commit_message="Update ChromaDB index",
        )

        # 4. Subir DATA_CARD.md como README del dataset
        if args.data_card.is_file():
            print(f"📤 Subiendo {args.data_card.name} → README.md del dataset …")
            api.upload_file(
                path_or_fileobj=str(args.data_card),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message="Update DATA_CARD",
            )
        else:
            print(f"⚠️  No existe {args.data_card}; se omite Data Card.", file=sys.stderr)

        # 5. Tag opcional
        if args.revision_tag:
            try:
                api.create_tag(
                    repo_id=repo_id,
                    repo_type="dataset",
                    tag=args.revision_tag,
                )
                print(f"🏷️  Tag creado: {args.revision_tag}")
            except Exception as exc:
                print(f"⚠️  No se pudo crear el tag {args.revision_tag}: {exc}", file=sys.stderr)

        print()
        print(f"✅ Dataset publicado: https://huggingface.co/datasets/{repo_id}")
        print()
        print("Para usarlo desde el server:")
        print(f"  export RAG_CHROMA_DATASET={repo_id}")
        if args.revision_tag:
            print(f"  export RAG_CHROMA_REVISION={args.revision_tag}")
        return 0
    finally:
        # Limpieza del staging temporal
        try:
            shutil.rmtree(staging)
            print(f"🧹 Staging eliminado: {staging}", file=sys.stderr)
        except Exception as exc:
            print(f"⚠️  No se pudo limpiar {staging}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
