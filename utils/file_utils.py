"""
File storage + versioning helpers for the Resource Manager.

Files are never overwritten. Each resource gets its own sub-folder inside
knowledge/<category_folder>/<resource_slug>/ containing v1, v2, v3... copies,
so users can compare versions later.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = ROOT_DIR / "knowledge"


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "resource"


def resource_dir(category_folder: str, resource_name: str) -> Path:
    d = KNOWLEDGE_DIR / category_folder / slugify(resource_name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def next_version_number(category_folder: str, resource_name: str) -> int:
    d = resource_dir(category_folder, resource_name)
    existing = [p for p in d.glob("v*") if p.is_dir()]
    versions = []
    for p in existing:
        m = re.match(r"v(\d+)", p.name)
        if m:
            versions.append(int(m.group(1)))
    return (max(versions) + 1) if versions else 1


def store_new_version(category_folder: str, resource_name: str, source_path: Optional[str],
                       uploaded_bytes: Optional[bytes] = None,
                       uploaded_filename: Optional[str] = None) -> Path:
    """Copy an uploaded/refreshed file into knowledge/<cat>/<slug>/vN/<filename>.

    Accepts either a local source_path to copy, or raw uploaded_bytes with a
    filename (as returned by Streamlit's file_uploader).
    """
    version = next_version_number(category_folder, resource_name)
    version_dir = resource_dir(category_folder, resource_name) / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=True)

    if uploaded_bytes is not None and uploaded_filename:
        dest = version_dir / uploaded_filename
        with open(dest, "wb") as f:
            f.write(uploaded_bytes)
        return dest

    if source_path:
        src = Path(source_path)
        dest = version_dir / src.name
        shutil.copy2(src, dest)
        return dest

    raise ValueError("Must supply either source_path or uploaded_bytes+uploaded_filename")


def list_versions(category_folder: str, resource_name: str) -> List[Path]:
    d = resource_dir(category_folder, resource_name)
    versions = sorted(
        [p for p in d.glob("v*") if p.is_dir()],
        key=lambda p: int(re.match(r"v(\d+)", p.name).group(1)),
    )
    return versions


def extract_text(file_path: Path) -> str:
    """Best-effort plain-text extraction across supported document types.

    Falls back gracefully (returns an empty string) rather than raising,
    since chunking/embedding downstream should never crash the UI.
    """
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        if suffix == ".docx":
            import docx

            doc = docx.Document(str(file_path))
            return "\n".join(p.text for p in doc.paragraphs)

        if suffix == ".pptx":
            from pptx import Presentation

            prs = Presentation(str(file_path))
            chunks = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        chunks.append(shape.text)
            return "\n".join(chunks)

        if suffix in (".xlsx", ".xls", ".csv"):
            import pandas as pd

            if suffix == ".csv":
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            return df.to_csv(index=False)

        if suffix in (".txt", ".md"):
            return file_path.read_text(encoding="utf-8", errors="ignore")

    except Exception:
        return ""

    return ""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Simple sliding-window chunker (character-based, good enough for RAG)."""
    if not text:
        return []
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks
