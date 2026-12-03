"""Stage 2: turn an uploaded PDF into text, store it and index it for RAG."""

import pymupdf
from sqlalchemy import select

from app.config import get_settings
from app.database.db import session_scope
from app.database.models import Resume
from app.services import vector_service


class ResumeError(ValueError):
    """The upload can't be used as a resume (not a PDF, empty, too big)."""


def extract_pdf_text(data: bytes) -> tuple[str, int]:
    """Plain text of a PDF and its page count."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # pymupdf raises several types for bad files
        raise ResumeError("That file isn't a readable PDF.") from e
    with doc:
        pages = [page.get_text("text") for page in doc]
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    return text, len(pages)


def save_resume(user_id: int, filename: str, data: bytes) -> dict:
    s = get_settings()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise ResumeError(f"PDF is larger than {s.max_upload_mb} MB.")
    text, pages = extract_pdf_text(data)
    if len(text) < 50:
        raise ResumeError("No text found in that PDF. Scanned images aren't supported yet.")

    with session_scope() as db:
        resume = Resume(user_id=user_id, filename=filename, pages=pages, chars=len(text), chunks=0)
        db.add(resume)
        db.flush()
        (s.uploads_dir / f"{resume.id}.pdf").write_bytes(data)
        (s.uploads_dir / f"{resume.id}.txt").write_text(text)
        resume.chunks = vector_service.index_resume(resume.id, user_id, text)
        return resume.to_dict()


def list_resumes(user_id: int) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(Resume).where(Resume.user_id == user_id).order_by(Resume.id.desc()))
        return [r.to_dict() for r in rows]


def get_resume(user_id: int, resume_id: int) -> dict | None:
    with session_scope() as db:
        r = db.get(Resume, resume_id)
        return r.to_dict() if r and r.user_id == user_id else None


def get_resume_text(user_id: int, resume_id: int) -> str | None:
    if not get_resume(user_id, resume_id):
        return None
    path = get_settings().uploads_dir / f"{resume_id}.txt"
    return path.read_text() if path.exists() else None


def latest_resume_id(user_id: int) -> int | None:
    rows = list_resumes(user_id)
    return rows[0]["id"] if rows else None
