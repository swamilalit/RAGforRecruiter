"""Load resumes (PDF, Markdown, plain text) and split them into section-aware chunks.

Each chunk keeps the candidate it belongs to and the resume section it came from, so
retrieval can be filtered by candidate and answers can cite "Jane Doe / Experience".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".txt"}

# Headings that commonly start a resume section. Matched case-insensitively against a
# whole line (optionally prefixed with markdown '#').
SECTION_WORDS = (
    "summary|profile|objective|about|experience|work experience|employment|"
    "professional experience|projects|education|skills|technical skills|certifications|"
    "awards|publications|languages|interests|volunteering"
)
HEADING_RE = re.compile(rf"^\s*#{{0,3}}\s*({SECTION_WORDS})\s*:?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    candidate_id: str
    candidate_name: str
    section: str
    text: str


@dataclass
class Resume:
    candidate_id: str
    candidate_name: str
    text: str
    path: Path | None = None
    sections: list[tuple[str, str]] = field(default_factory=list)


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def guess_name(text: str, fallback: str) -> str:
    """The first non-empty line of a resume is almost always the candidate's name."""
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line and len(line.split()) <= 5 and not HEADING_RE.match(line):
            return line
    return fallback


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section, body) pairs. Text before the first heading becomes 'Header'."""
    sections: list[tuple[str, str]] = []
    current, buf = "Header", []
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            if any(s.strip() for s in buf):
                sections.append((current, "\n".join(buf).strip()))
            current, buf = m.group(1).title(), []
        else:
            buf.append(line)
    if any(s.strip() for s in buf):
        sections.append((current, "\n".join(buf).strip()))
    return sections


def window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split long text on paragraph/line boundaries into pieces of at most max_chars."""
    if len(text) <= max_chars:
        return [text]
    lines, pieces, buf = text.splitlines(), [], ""
    for line in lines:
        if buf and len(buf) + len(line) + 1 > max_chars:
            pieces.append(buf.strip())
            buf = buf[-overlap:] if overlap else ""
        buf += line + "\n"
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def load_resume(path: Path) -> Resume:
    text = read_text(path)
    candidate_id = path.stem
    name = guess_name(text, fallback=candidate_id)
    return Resume(candidate_id, name, text, path, split_sections(text))


def load_dir(folder: Path) -> list[Resume]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUPPORTED)
    return [load_resume(p) for p in files]


def chunk_resumes(resumes: list[Resume], max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for r in resumes:
        sections = r.sections or split_sections(r.text)
        for s_idx, (section, body) in enumerate(sections):
            for p_idx, piece in enumerate(window(body, max_chars, overlap)):
                # Prefix with name + section so both retrievers see who/what the text is about.
                text = f"{r.candidate_name} | {section}\n{piece}"
                chunks.append(
                    Chunk(
                        f"{r.candidate_id}:{s_idx}:{p_idx}",
                        r.candidate_id,
                        r.candidate_name,
                        section,
                        text,
                    )
                )
    return chunks
