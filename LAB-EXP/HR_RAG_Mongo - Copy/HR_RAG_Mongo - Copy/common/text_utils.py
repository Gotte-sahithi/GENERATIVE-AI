"""
Small helpers shared by Exp 14 (ingestion) and Exp 16 (chunk-size experiment):
    load_pages()   read every PDF, page by page
    clean()        remove the noise that PDF extraction adds
    chunk_text()   split text into overlapping chunks
    make_doc_info()  doc_id and title from a file name
"""
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader


def make_doc_info(file_name):
    """'Document 7_ Leave and Time Off Policies.pdf' -> ('doc07_leave', 'Leave and Time Off Policies')"""
    stem = Path(file_name).stem                       # Document 7_ Leave and Time Off Policies
    number = int(re.search(r"\d+", stem).group())     # 7
    title = stem.split("_", 1)[-1].strip()            # Leave and Time Off Policies
    first_word = re.sub(r"[^a-z]", "", title.split()[0].lower())
    return f"doc{number:02d}_{first_word}", title


def load_pages(docs_dir):
    """Return a list of pages: {file, doc_id, title, page, raw_text}."""
    pages = []
    files = sorted(Path(docs_dir).glob("*.pdf"), key=lambda f: int(re.search(r"\d+", f.stem).group()))
    for f in files:
        doc_id, title = make_doc_info(f.name)
        for page_no, page in enumerate(PdfReader(f).pages, start=1):
            pages.append({"file": f.name, "doc_id": doc_id, "title": title,
                          "page": page_no, "raw_text": page.extract_text() or ""})
    return pages


def clean(text):
    """Remove PDF noise but keep real content (numbers, symbols, punctuation)."""
    text = unicodedata.normalize("NFKC", text)        # special characters -> normal ones (e.g. ligatures)
    text = text.replace("**", "")                     # leftover bold markers, e.g. '** Ergonomics:**'
    text = text.replace("●", "•")                     # one simple bullet symbol
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # join words broken across lines: 'struc-\nture'
    text = re.sub(r"\s+", " ", text)                  # many spaces / newlines -> one space
    text = re.sub(r" ([.,;:)])", r"\1", text)          # 'law .' -> 'law.'
    return text.strip()


def chunk_text(text, size, overlap):
    """Split text into chunks of about `size` characters.
    Each new chunk starts `overlap` characters before the previous one ended,
    and chunks never cut a word in half."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                           # not the last piece:
            last_space = text.rfind(" ", start, end)  # end at a space, not mid-word
            if last_space > start + size // 2:
                end = last_space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap                         # step back to create the overlap
        if start > 0 and text[start - 1] != " ":      # move forward to the start of a word
            next_space = text.find(" ", start, end)
            if next_space != -1:
                start = next_space + 1
    return chunks
