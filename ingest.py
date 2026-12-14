"""Load .md/.txt/.pdf documents, chunk them by structure, and index them.

Usage: python -m knowledge_agent.ingest [--docs DIR] [--db FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from knowledge_agent.store import DEFAULT_DB, DEFAULT_DOCS, Store

SUPPORTED = {".md", ".txt", ".pdf"}
MAX_CHARS = 700
OVERLAP_CHARS = 120
# Bump when parsing or chunking logic changes, so unchanged files get re-indexed.
PIPELINE_VERSION = "3"
ROLES = ("employee", "manager", "admin")


@dataclass
class Line:
    text: str
    page: int | None = None


@dataclass
class Section:
    path: str
    role_access: list[str]
    lines: list[Line] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    role_access: list[str]
    version: str
    text: str
    ordinal: int
    title: str
    status: str
    authority: str
    effective_date: str
    page_start: int | None
    page_end: int | None


# ---------------------------------------------------------------- loading

def read_lines(path: Path) -> list[Line]:
    if path.suffix.lower() != ".pdf":
        return [Line(t.rstrip()) for t in path.read_text(encoding="utf-8-sig").splitlines()]

    from pypdf import PdfReader

    pages = [(p.extract_text() or "").splitlines() for p in PdfReader(path).pages]
    # Drop running headers/footers: page numbers, and edge lines seen on most pages.
    edges = Counter(t.strip() for p in pages for t in {*p[:1], *p[-1:]})
    repeated = {t for t, n in edges.items() if len(pages) > 1 and n > len(pages) / 2}
    lines = []
    for number, page in enumerate(pages, 1):
        for i, raw in enumerate(page):
            text = raw.strip()
            at_edge = i in (0, len(page) - 1)
            if re.fullmatch(r"Page \d+( of \d+)?", text) or (at_edge and text in repeated):
                continue
            lines.append(Line(text, number))
    if not lines:
        raise ValueError(f"{path.name}: no extractable text (scanned PDF? OCR is not supported)")
    return lines


META_LINE = re.compile(r"^([A-Za-z][A-Za-z_-]*):\s*(.*)$")


def split_metadata(lines: list[Line]) -> tuple[dict[str, str], list[Line]]:
    """Read a `---` front-matter block, or a leading run of `Key: value` lines."""
    fenced = bool(lines) and lines[0].text.strip() == "---"
    meta: dict[str, str] = {}
    i = 1 if fenced else 0
    while i < len(lines):
        text = lines[i].text.strip()
        if fenced and text == "---":
            i += 1
            break
        match = META_LINE.match(text)
        if not match:
            if fenced:
                raise ValueError(f"bad front-matter line: {text!r}")
            break
        meta[match[1].lower().replace("-", "_")] = match[2].strip()
        i += 1
    else:
        if fenced:
            raise ValueError("unterminated front matter")
    return meta, lines[i:]


def parse_roles(value: str) -> list[str]:
    roles = [r.strip().lower() for r in value.split(",") if r.strip()]
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown role(s): {', '.join(sorted(unknown))}")
    return [r for r in ROLES if r in roles]


# ---------------------------------------------------------------- structure

MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
TOP_HEADING = re.compile(r"^(\d+)\.\s+([A-Z][A-Z0-9 ,&/()'-]+)$")  # "3. ACCESS REQUESTS"
SUB_HEADING = re.compile(r"^(\d+(?:\.\d+)+)\s+([A-Z][^.:;]{0,69})$")  # "2.1 Password Rules"
ACCESS_TAG = re.compile(r"\s*\{access:\s*([^}]*)\}\s*$")


def split_sections(lines: list[Line], markdown: bool, doc_roles: list[str]) -> list[Section]:
    sections = [Section("Preamble", doc_roles)]
    stack: list[tuple[int, str, list[str]]] = []  # (level, label, roles)
    top_number = None
    for line in lines:
        text = line.text.strip()
        level = label = None
        if markdown:
            if m := MD_HEADING.match(text):
                level, label = len(m[1]), m[2].strip()
        elif m := TOP_HEADING.match(text):
            level, label, top_number = 2, f"{m[1]}. {m[2]}", m[1]
        elif (m := SUB_HEADING.match(text)) and m[1].split(".")[0] == top_number:
            level, label = 2 + m[1].count("."), f"{m[1]} {m[2]}"
        if level is None:
            sections[-1].lines.append(line)
            continue

        while stack and stack[-1][0] >= level:
            stack.pop()
        roles = stack[-1][2] if stack else doc_roles
        if tag := ACCESS_TAG.search(label):
            # A section may only narrow access, never widen it.
            roles = [r for r in parse_roles(tag[1]) if r in roles]
            label = ACCESS_TAG.sub("", label)
        stack.append((level, label, roles))
        # Drop the H1 document title from the path; it is stored as `title`.
        path = [lab for lvl, lab, _ in stack if not (markdown and lvl == 1)]
        sections.append(Section(" > ".join(path) or "Preamble", roles))
    return [s for s in sections if any(l.text.strip() for l in s.lines)]


# ---------------------------------------------------------------- chunking

def to_units(section: Section) -> list[Line]:
    """Break a section into indivisible units: sentences, list items, table rows."""
    blocks: list[list[Line]] = [[]]
    for line in section.lines:
        text = line.text.strip()
        if not text:
            blocks.append([])
        elif text.startswith(("|", "- ", "* ")):
            blocks += [[Line(text, line.page)], []]
        else:
            blocks[-1].append(Line(text, line.page))

    units: list[Line] = []
    for block in filter(None, blocks):
        if block[0].text.startswith("|"):
            units += block
            continue
        # Re-join hard-wrapped lines, then split into sentences, keeping page numbers.
        buffer, page = "", None
        for line in block:
            page = page if buffer else line.page
            buffer = f"{buffer} {line.text}".strip()
            *done, buffer = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9#])", buffer)
            for sentence in done:
                units.append(Line(sentence, page))
                page = line.page
        if buffer:
            units.append(Line(buffer, page))
    # Hard-split anything still too long (e.g. unpunctuated PDF text) on spaces.
    result = []
    for unit in units:
        text = unit.text
        while len(text) > MAX_CHARS:
            cut = text.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            result.append(Line(text[:cut], unit.page))
            text = text[cut:].strip()
        result.append(Line(text, unit.page))
    return result


def window(units: list[Line]) -> list[list[Line]]:
    """Group units into chunks of about MAX_CHARS, overlapping by whole units."""
    chunks: list[list[Line]] = []
    current: list[Line] = []
    size = 0
    header = units[:2] if len(units) > 2 and set(units[1].text) <= set("|-: ") else []
    for unit in units:
        if current and size + len(unit.text) > MAX_CHARS:
            chunks.append(current)
            tail: list[Line] = []
            for prev in reversed(current):
                if sum(len(u.text) for u in tail) + len(prev.text) > OVERLAP_CHARS:
                    break
                tail.insert(0, prev)
            if header and unit.text.startswith("|"):  # repeat table header
                tail = header + [u for u in tail if u not in header]
            current = tail
            size = sum(len(u.text) + 1 for u in current)
        current.append(unit)
        size += len(unit.text) + 1
    if current:
        chunks.append(current)
    return chunks


def join_units(units: list[Line]) -> str:
    """One unit per line: keeps tables and lists readable and citable."""
    return "\n".join(u.text for u in units)


def chunk_document(path: Path, source: str) -> list[Chunk]:
    meta, body = split_metadata(read_lines(path))
    doc_id = meta.get("doc_id") or meta.get("document_id") or path.stem.upper()
    # Fail closed: a document without an access list is visible to admins only.
    roles = parse_roles(meta.get("role_access", "")) or ["admin"]
    chunks: list[Chunk] = []
    for section in split_sections(body, path.suffix.lower() == ".md", roles):
        for units in window(to_units(section)):
            text = join_units(units)
            ordinal = len(chunks)
            digest = hashlib.sha256(f"{doc_id}|{section.path}|{ordinal}|{text}".encode())
            pages = [u.page for u in units if u.page]
            chunks.append(Chunk(
                chunk_id=f"{doc_id}:{digest.hexdigest()[:12]}",
                doc_id=doc_id,
                source=source,
                section=section.path,
                role_access=section.role_access,
                version=meta.get("version", "unversioned"),
                text=text,
                ordinal=ordinal,
                title=meta.get("title", path.stem),
                status=meta.get("status", "active").lower(),
                authority=meta.get("authority", "note").lower(),
                effective_date=meta.get("effective_date", ""),
                page_start=min(pages, default=None),
                page_end=max(pages, default=None),
            ))
    return chunks


# ---------------------------------------------------------------- indexing

def fingerprint(path: Path) -> str:
    seed = f"{PIPELINE_VERSION}|{MAX_CHARS}|{OVERLAP_CHARS}|".encode()
    return hashlib.sha256(seed + path.read_bytes()).hexdigest()


def ingest(docs_dir: Path = DEFAULT_DOCS, db_path: Path = DEFAULT_DB) -> list[dict]:
    """Sync the index with docs_dir. All-or-nothing: any error rolls back."""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        # Guard: a mistyped path must not look like "every document was deleted".
        raise FileNotFoundError(f"docs directory not found: {docs_dir}")
    files = sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)

    stats: list[dict] = []
    with Store(db_path) as store, store.db:
        indexed = store.documents()
        seen_ids: dict[str, str] = {}
        for path in files:
            source = path.relative_to(docs_dir).as_posix()
            digest = fingerprint(path)
            old = indexed.get(source)
            if old and old["fingerprint"] == digest:
                doc_id, count, status = old["doc_id"], old["chunks"], "unchanged"
                chunks = None
            else:
                chunks = chunk_document(path, source)
                if not chunks:
                    raise ValueError(f"{source}: no content to index")
                doc_id, count = chunks[0].doc_id, len(chunks)
                status = "updated" if old else "added"
            if doc_id in seen_ids:
                raise ValueError(f"duplicate doc_id {doc_id}: {seen_ids[doc_id]} and {source}")
            seen_ids[doc_id] = source
            if chunks:
                store.delete_document(source)
            stats.append({"source": source, "doc_id": doc_id, "chunks": count,
                          "status": status, "fingerprint": digest, "new": chunks})

        for source, old in indexed.items():
            if source not in {s["source"] for s in stats}:
                store.delete_document(source)
                stats.append({"source": source, "doc_id": old["doc_id"], "chunks": 0,
                              "status": "removed", "new": None})
        # Insert after all deletes so renamed files do not collide on doc_id.
        for row in stats:
            if row["new"]:
                store.add_document(row["source"], row["doc_id"], row["fingerprint"], row["new"])
    return [{k: row[k] for k in ("source", "doc_id", "chunks", "status")} for row in stats]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_agent.ingest", description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args(argv)
    try:
        stats = ingest(args.docs, args.db)
    except (ValueError, FileNotFoundError) as error:
        print(f"ingest failed, index unchanged: {error}", file=sys.stderr)
        return 1

    print(f"{'document':<34}{'doc_id':<15}{'status':<11}{'chunks':>6}")
    for row in stats:
        print(f"{row['source']:<34}{row['doc_id']:<15}{row['status']:<11}{row['chunks']:>6}")
    live = [r for r in stats if r["status"] != "removed"]
    print(f"\n{len(live)} documents, {sum(r['chunks'] for r in live)} chunks in {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
