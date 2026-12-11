"""Text extraction for the knowledge base (PDF + DOCX).

The Colab prototype called `files.upload()` and relied on `PdfReader`. Here the
corpus is read from `Resources/` on disk, so ingestion is repeatable and
versionable. DOCX is parsed with the standard library to avoid another
dependency; PDF uses pypdf.
"""

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader


@dataclass
class Page:
    doc_id: str
    title: str
    source: str          # file name, never an absolute path
    page: int | None
    doc_type: str        # "pdf" | "docx"
    text: str
    sha256: str

    def as_dict(self):
        return asdict(self)


_PAGE_NUMBER = re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$")
_WS = re.compile(r"[ \t\u00a0]+")


def clean_text(text):
    """Normalise whitespace, rejoin hyphenated line breaks, drop page numbers."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # "depres-\nsion" -> "depression"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = []
    for line in text.split("\n"):
        if _PAGE_NUMBER.match(line):
            continue
        line = _WS.sub(" ", line).strip()
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _doc_id(path):
    return hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]


def extract_pdf(path):
    path = Path(path)
    doc_id, title = _doc_id(path), path.stem
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pages = []
    reader = PdfReader(str(path))
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        text = clean_text(raw)
        pages.append(
            Page(doc_id, title, path.name, number, "pdf", text, digest)
        )
    return pages


_DOCX_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def extract_docx(path):
    """DOCX -> one Page, text read from the main document part."""
    path = Path(path)
    doc_id, title = _doc_id(path), path.stem
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    parts = []
    with zipfile.ZipFile(path) as zf:
        for name in ("word/document.xml",):
            if name not in zf.namelist():
                continue
            root = ElementTree.fromstring(zf.read(name))
            for para in root.iter(f"{{{_DOCX_NS['w']}}}p"):
                text = "".join(
                    node.text or "" for node in para.iter(f"{{{_DOCX_NS['w']}}}t")
                )
                parts.append(text)
    return [Page(doc_id, title, path.name, None, "docx",
                 clean_text("\n\n".join(parts)), digest)]


def extract_all(resources_dir):
    """Extract every supported file, in stable name order."""
    resources_dir = Path(resources_dir)
    pages = []
    for path in sorted(resources_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages.extend(extract_pdf(path))
        elif suffix == ".docx":
            pages.extend(extract_docx(path))
    return pages


def coverage_report(pages):
    """Chars per document — identifies files with no usable text layer."""
    by_doc = {}
    for page in pages:
        entry = by_doc.setdefault(
            page.source,
            {"pages": 0, "empty_pages": 0, "chars": 0, "doc_type": page.doc_type},
        )
        entry["pages"] += 1
        entry["chars"] += len(page.text)
        if len(page.text) < 40:
            entry["empty_pages"] += 1
    return by_doc
