import base64
import hashlib
import io
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import requests

from scanner import CodeChunk

DEFAULT_VLM_MODEL = os.environ.get("LOCAL_RAG_VLM_MODEL", "qwen3-vl:4b")
_VLM_SYSTEM_PROMPT = (
    "You describe technical images concisely for search indexing. "
    "Include visible text, chart metrics, diagram labels, and layout. /no_think"
)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
MAX_BINARY_FILE_BYTES = 25 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ZIP_RATIO = 100.0
MAX_ZIP_ENTRIES = 2000
MAX_IMAGE_PIXELS = 25_000_000

_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def validate_binary_file(path: Path, max_bytes: int = MAX_BINARY_FILE_BYTES) -> None:
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"File exceeds size limit ({size} > {max_bytes} bytes): {path.name}")


def validate_zip_archive(
    path: Path,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_ZIP_RATIO,
    max_entries: int = MAX_ZIP_ENTRIES,
) -> None:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise ValueError(f"Archive has too many entries ({len(infos)} > {max_entries})")
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ".." in name.split("/"):
                    raise ValueError(f"Archive contains unsafe path entry: {info.filename}")
                total_uncompressed += max(0, info.file_size)
                total_compressed += max(0, info.compress_size)
                if total_uncompressed > max_uncompressed_bytes:
                    raise ValueError(
                        f"Archive uncompressed size exceeds limit ({total_uncompressed} > {max_uncompressed_bytes})"
                    )
            if total_compressed > 0 and (total_uncompressed / total_compressed) > max_ratio:
                raise ValueError(
                    f"Archive compression ratio exceeds limit ({total_uncompressed / total_compressed:.1f}x > {max_ratio}x)"
                )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid zip/Office archive: {path.name}") from exc


def resolve_safe_repo_path(repo_root: Path, doc_path: Path, ref_path: str) -> Optional[Path]:
    raw = ref_path.strip().strip("<>")
    if not raw or _URL_SCHEME_RE.match(raw):
        return None
    raw = raw.split("#", 1)[0].split("?", 1)[0]
    if not raw or Path(raw).is_absolute():
        return None
    try:
        root_resolved = repo_root.resolve()
        candidate = (doc_path.parent / raw).resolve()
        if not candidate.is_relative_to(root_resolved):
            return None
        if not candidate.is_file():
            return None
        return candidate
    except OSError:
        return None


def open_safe_image(path: Path, max_pixels: int = MAX_IMAGE_PIXELS):
    from PIL import Image

    validate_binary_file(path)
    Image.MAX_IMAGE_PIXELS = max_pixels
    img = Image.open(path)
    w, h = img.size
    if w * h > max_pixels:
        img.close()
        raise ValueError(f"Image exceeds pixel limit ({w}x{h} > {max_pixels})")
    return img


def extract_markdown_multimodal_chunks(
    content: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    repo_root: Path,
    max_chars: int = 3200,
) -> Tuple[List[CodeChunk], List[Dict[str, Any]]]:
    """Extract Markdown tables, block LaTeX equations, and safe local image refs."""
    lines = content.splitlines()
    chunks: List[CodeChunk] = []
    image_refs: List[Dict[str, Any]] = []
    doc_path = Path(abs_path)

    table_idx = 0
    eq_idx = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        # Block LaTeX equation: $$...$$ (single-line or multi-line)
        stripped = line.strip()
        if stripped.startswith("$$"):
            start = i
            if len(stripped) > 2 and stripped.endswith("$$"):
                end = i
                i += 1
            else:
                j = i + 1
                while j < n and not lines[j].strip().endswith("$$"):
                    j += 1
                end = j if j < n else n - 1
                i = end + 1
            eq_text = "\n".join(lines[start : end + 1]).strip()
            if eq_text:
                eq_idx += 1
                if len(eq_text) <= max_chars:
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            abs_path=abs_path,
                            start_line=start + 1,
                            end_line=end + 1,
                            content=eq_text,
                            file_hash=file_hash,
                            symbol=f"md_equation_{eq_idx}",
                            truncated=False,
                            modality="equation",
                        )
                    )
                else:
                    eq_parts = _split_text_chunks(
                        eq_text,
                        rel_path=rel_path,
                        abs_path=abs_path,
                        file_hash=file_hash,
                        symbol=f"md_equation_{eq_idx}",
                        modality="equation",
                        max_chars=max_chars,
                    )
                    for part in eq_parts:
                        part.start_line = start + 1
                        part.end_line = end + 1
                    chunks.extend(eq_parts)
            continue

        # Markdown pipe table: header row + separator row + body rows
        if "|" in line and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            start = i
            j = i + 2
            while j < n and "|" in lines[j] and lines[j].strip():
                j += 1
            end = j - 1
            table_text = "\n".join(lines[start : end + 1]).strip()
            table_idx += 1
            chunks.extend(
                _split_markdown_table_chunks(
                    table_text=table_text,
                    rel_path=rel_path,
                    abs_path=abs_path,
                    file_hash=file_hash,
                    symbol=f"md_table_{table_idx}",
                    start_line=start + 1,
                    end_line=end + 1,
                    max_chars=max_chars,
                )
            )
            i = j
            continue

        # Safe local Markdown image links
        for match in _MD_IMAGE_RE.finditer(line):
            alt_text, target = match.group(1).strip(), match.group(2).strip()
            resolved = resolve_safe_repo_path(repo_root, doc_path, target)
            if resolved is not None:
                ctx_start = max(0, i - 2)
                ctx_end = min(n, i + 3)
                context = "\n".join(lines[ctx_start:ctx_end]).strip()
                image_refs.append(
                    {
                        "alt": alt_text,
                        "image_path": resolved,
                        "line": i + 1,
                        "context": context[:500],
                    }
                )
        i += 1

    return chunks, image_refs


_LATEX_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


def _format_rows_as_markdown_table(rows: List[List[Any]]) -> str:
    cleaned: List[List[str]] = []
    for row in rows:
        cells = [
            " ".join(str(cell).split()).replace("|", "\\|") if cell is not None else ""
            for cell in row
        ]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep] + body)


def _split_markdown_table_chunks(
    table_text: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    symbol: str,
    start_line: int = 1,
    end_line: Optional[int] = None,
    page: Optional[int] = None,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    """Split large Markdown tables by row boundaries, repeating header + separator on every chunk."""
    clean = table_text.strip()
    if not clean:
        return []
    lines = clean.splitlines()
    computed_end = end_line if end_line is not None else max(start_line, start_line + len(lines) - 1)
    if len(clean) <= max_chars:
        return [
            CodeChunk(
                file_path=rel_path,
                abs_path=abs_path,
                start_line=start_line,
                end_line=computed_end,
                content=clean,
                file_hash=file_hash,
                symbol=symbol,
                truncated=False,
                modality="table",
                page=page,
            )
        ]

    if len(lines) < 3 or not _MD_TABLE_SEP_RE.match(lines[1]):
        parts = _split_text_chunks(
            clean,
            rel_path=rel_path,
            abs_path=abs_path,
            file_hash=file_hash,
            symbol=symbol,
            modality="table",
            page=page,
            max_chars=max_chars,
        )
        for p in parts:
            p.start_line = start_line
            p.end_line = computed_end
        return parts

    header_lines = [lines[0], lines[1]]
    header_prefix = "\n".join(header_lines)
    if len(header_prefix) + 2 >= max_chars:
        parts = _split_text_chunks(
            clean,
            rel_path=rel_path,
            abs_path=abs_path,
            file_hash=file_hash,
            symbol=symbol,
            modality="table",
            page=page,
            max_chars=max_chars,
        )
        for p in parts:
            p.start_line = start_line
            p.end_line = computed_end
        return parts

    body_rows = lines[2:]
    chunks: List[CodeChunk] = []
    cur_rows: List[str] = []
    cur_len = len(header_prefix)
    cur_first_idx = 0
    part = 0

    def _flush(rows_buf: List[str], first_body_idx: int, last_body_idx: int) -> None:
        nonlocal part
        if not rows_buf:
            return
        part += 1
        sym = symbol if part == 1 else f"{symbol}_part{part}"
        content = header_prefix + "\n" + "\n".join(rows_buf)
        s_ln = start_line if part == 1 else start_line + 2 + first_body_idx
        e_ln = min(computed_end, start_line + 2 + last_body_idx) if end_line is not None else max(1, len(content.splitlines()))
        chunks.append(
            CodeChunk(
                file_path=rel_path,
                abs_path=abs_path,
                start_line=s_ln,
                end_line=max(s_ln, e_ln),
                content=content,
                file_hash=file_hash,
                symbol=sym,
                truncated=False,
                modality="table",
                page=page,
            )
        )

    avail_for_row = max(64, max_chars - len(header_prefix) - 1)
    for idx, row in enumerate(body_rows):
        if len(row) > avail_for_row:
            _flush(cur_rows, cur_first_idx, idx - 1)
            cur_rows = []
            cur_len = len(header_prefix)
            # Split single oversized row across multiple chunks keeping header context
            pos = 0
            while pos < len(row):
                piece = row[pos : pos + avail_for_row]
                part += 1
                sym = symbol if part == 1 else f"{symbol}_part{part}"
                content = header_prefix + "\n" + piece
                s_ln = start_line + 2 + idx
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        abs_path=abs_path,
                        start_line=s_ln,
                        end_line=s_ln,
                        content=content,
                        file_hash=file_hash,
                        symbol=sym,
                        truncated=False,
                        modality="table",
                        page=page,
                    )
                )
                pos += avail_for_row
            cur_first_idx = idx + 1
            continue

        added_len = 1 + len(row)
        if cur_rows and (cur_len + added_len) > max_chars:
            _flush(cur_rows, cur_first_idx, idx - 1)
            cur_rows = [row]
            cur_len = len(header_prefix) + added_len
            cur_first_idx = idx
        else:
            if not cur_rows:
                cur_first_idx = idx
            cur_rows.append(row)
            cur_len += added_len

    _flush(cur_rows, cur_first_idx, len(body_rows) - 1)
    return chunks


def _split_text_chunks(
    text: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    symbol: str,
    modality: str = "doc",
    page: Optional[int] = None,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    clean = text.strip()
    if not clean:
        return []
    chunks: List[CodeChunk] = []
    step = max(256, max_chars - 200)
    idx = 0
    part = 0
    while idx < len(clean):
        part += 1
        piece = clean[idx : idx + max_chars].strip()
        if piece:
            sym = symbol if part == 1 else f"{symbol}_part{part}"
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    abs_path=abs_path,
                    start_line=1,
                    end_line=max(1, len(piece.splitlines())),
                    content=piece,
                    file_hash=file_hash,
                    symbol=sym,
                    modality=modality,
                    page=page,
                )
            )
        if idx + max_chars >= len(clean):
            break
        idx += step
    return chunks


def parse_pdf_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    max_pages: int = 200,
    max_images: int = 20,
    max_chars: int = 3200,
) -> Tuple[List[CodeChunk], List[Dict[str, Any]]]:
    """Parse PDF text, tables, LaTeX blocks, and embedded image references."""
    import pymupdf

    validate_binary_file(path)
    abs_path = str(path.resolve())
    chunks: List[CodeChunk] = []
    image_refs: List[Dict[str, Any]] = []

    doc = pymupdf.open(abs_path)
    try:
        total_pages = min(len(doc), max_pages)
        for p_idx in range(total_pages):
            page = doc[p_idx]
            page_num = p_idx + 1
            page_text = (page.get_text("text") or "").strip()

            if page_text:
                chunks.extend(
                    _split_text_chunks(
                        page_text,
                        rel_path=rel_path,
                        abs_path=abs_path,
                        file_hash=file_hash,
                        symbol=f"page_{page_num}",
                        modality="doc",
                        page=page_num,
                        max_chars=max_chars,
                    )
                )
                for eq_idx, m in enumerate(_LATEX_BLOCK_RE.finditer(page_text), 1):
                    eq = f"$$\n{m.group(1).strip()}\n$$"
                    chunks.extend(
                        _split_text_chunks(
                            eq,
                            rel_path=rel_path,
                            abs_path=abs_path,
                            file_hash=file_hash,
                            symbol=f"page_{page_num}_equation_{eq_idx}",
                            modality="equation",
                            page=page_num,
                            max_chars=max_chars,
                        )
                    )

            # Extract structured tables if supported by PyMuPDF version (fast pre-check skips plain-text pages)
            if hasattr(page, "find_tables"):
                try:
                    has_drawings = True
                    if hasattr(page, "get_drawings"):
                        has_drawings = bool(page.get_drawings())
                    if has_drawings:
                        finder = page.find_tables()
                        for t_idx, tbl in enumerate(getattr(finder, "tables", []), 1):
                            md_tbl = _format_rows_as_markdown_table(tbl.extract())
                            if md_tbl:
                                chunks.extend(
                                    _split_markdown_table_chunks(
                                        table_text=md_tbl,
                                        rel_path=rel_path,
                                        abs_path=abs_path,
                                        file_hash=file_hash,
                                        symbol=f"page_{page_num}_table_{t_idx}",
                                        page=page_num,
                                        max_chars=max_chars,
                                    )
                                )
                except Exception:
                    pass

            # Collect embedded image refs and emit deterministic image chunks for VLM enrichment
            if len(image_refs) < max_images:
                seen_xrefs = set()
                img_idx = 0
                for img_info in page.get_images(full=True):
                    xref = int(img_info[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    img_idx += 1
                    ctx_snippet = page_text[:400]
                    image_refs.append(
                        {
                            "pdf_path": path.resolve(),
                            "xref": xref,
                            "page": page_num,
                            "context": ctx_snippet,
                        }
                    )
                    placeholder = f"Embedded PDF Image (page {page_num}, xref {xref})"
                    if ctx_snippet:
                        placeholder += f"\nContext: {ctx_snippet}"
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            abs_path=abs_path,
                            start_line=1,
                            end_line=max(1, len(placeholder.splitlines())),
                            content=placeholder[:max_chars],
                            file_hash=file_hash,
                            symbol=f"pdf_page_{page_num}_img_{img_idx}_xref_{xref}",
                            truncated=len(placeholder) > max_chars,
                            modality="image",
                            page=page_num,
                        )
                    )
                    if len(image_refs) >= max_images:
                        break
    finally:
        doc.close()

    return chunks, image_refs


def parse_docx_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    """Parse DOCX paragraphs and tables with zip-bomb validation."""
    import docx

    validate_binary_file(path)
    validate_zip_archive(path)
    abs_path = str(path.resolve())
    document = docx.Document(abs_path)
    chunks: List[CodeChunk] = []

    paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    if paragraphs:
        chunks.extend(
            _split_text_chunks(
                "\n\n".join(paragraphs),
                rel_path=rel_path,
                abs_path=abs_path,
                file_hash=file_hash,
                symbol="docx_body",
                modality="doc",
                max_chars=max_chars,
            )
        )

    for t_idx, table in enumerate(document.tables, 1):
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        md_tbl = _format_rows_as_markdown_table(rows)
        if md_tbl:
            chunks.extend(
                _split_markdown_table_chunks(
                    table_text=md_tbl,
                    rel_path=rel_path,
                    abs_path=abs_path,
                    file_hash=file_hash,
                    symbol=f"docx_table_{t_idx}",
                    max_chars=max_chars,
                )
            )

    return chunks


def parse_pptx_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    max_slides: int = 200,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    """Parse PPTX slide text and tables per slide with zip-bomb validation."""
    from pptx import Presentation

    validate_binary_file(path)
    validate_zip_archive(path)
    abs_path = str(path.resolve())
    prs = Presentation(abs_path)
    chunks: List[CodeChunk] = []

    for s_idx, slide in enumerate(list(prs.slides)[:max_slides], 1):
        texts: List[str] = []
        t_idx = 0
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                t_idx += 1
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                md_tbl = _format_rows_as_markdown_table(rows)
                if md_tbl:
                    chunks.extend(
                        _split_markdown_table_chunks(
                            table_text=md_tbl,
                            rel_path=rel_path,
                            abs_path=abs_path,
                            file_hash=file_hash,
                            symbol=f"slide_{s_idx}_table_{t_idx}",
                            page=s_idx,
                            max_chars=max_chars,
                        )
                    )
            elif getattr(shape, "has_text_frame", False):
                txt = (shape.text_frame.text or "").strip()
                if txt:
                    texts.append(txt)

        if texts:
            chunks.extend(
                _split_text_chunks(
                    "\n".join(texts),
                    rel_path=rel_path,
                    abs_path=abs_path,
                    file_hash=file_hash,
                    symbol=f"slide_{s_idx}",
                    modality="doc",
                    page=s_idx,
                    max_chars=max_chars,
                )
            )

    return chunks


def parse_xlsx_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    max_sheets: int = 30,
    max_rows: int = 500,
    max_cols: int = 50,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    """Parse XLSX sheets into Markdown table chunks with row/col and zip-bomb limits."""
    import openpyxl

    validate_binary_file(path)
    validate_zip_archive(path)
    abs_path = str(path.resolve())
    chunks: List[CodeChunk] = []

    wb = openpyxl.load_workbook(abs_path, read_only=True, data_only=True)
    try:
        for s_idx, sheet_name in enumerate(wb.sheetnames[:max_sheets], 1):
            ws = wb[sheet_name]
            rows: List[List[Any]] = []
            for r_idx, row in enumerate(ws.iter_rows(max_row=max_rows, max_col=max_cols, values_only=True)):
                if any(cell is not None and str(cell).strip() for cell in row):
                    rows.append(list(row))
                if r_idx + 1 >= max_rows:
                    break
            md_tbl = _format_rows_as_markdown_table(rows)
            if md_tbl:
                chunks.extend(
                    _split_text_chunks(
                        md_tbl,
                        rel_path=rel_path,
                        abs_path=abs_path,
                        file_hash=file_hash,
                        symbol=f"sheet_{sheet_name}",
                        modality="table",
                        page=s_idx,
                        max_chars=max_chars,
                    )
                )
    finally:
        wb.close()

    return chunks


def prepare_image_base64(
    image_source: Union[Path, bytes],
    max_dim: int = 768,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Tuple[str, Tuple[int, int]]:
    """Validate, downscale if needed, and encode an image as JPEG base64."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = max_pixels
    if isinstance(image_source, Path):
        img = open_safe_image(image_source, max_pixels=max_pixels)
    else:
        img = Image.open(io.BytesIO(image_source))
        w, h = img.size
        if w * h > max_pixels:
            img.close()
            raise ValueError(f"Image exceeds pixel limit ({w}x{h} > {max_pixels})")

    try:
        orig_size = img.size
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii"), orig_size
    finally:
        img.close()


def _make_ollama_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def unload_ollama_model(
    model: Optional[str] = None,
    ollama_url: str = OLLAMA_BASE_URL,
    session: Optional[requests.Session] = None,
) -> None:
    active_model = model or os.environ.get("LOCAL_RAG_VLM_MODEL", DEFAULT_VLM_MODEL)
    sess = session or _make_ollama_session()
    try:
        sess.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={"model": active_model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=10,
        )
    except Exception:
        pass


def strip_vlm_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return cleaned.strip()


def extract_pdf_image_bytes(pdf_path: Path, xref: int) -> Optional[bytes]:
    """Lazily extract embedded image bytes for a specific PDF xref."""
    import pymupdf

    try:
        validate_binary_file(pdf_path)
        doc = pymupdf.open(str(pdf_path))
        try:
            info = doc.extract_image(int(xref))
            if not info or not info.get("image"):
                return None
            return bytes(info["image"])
        finally:
            doc.close()
    except Exception:
        return None


def _compute_vlm_cache_key(model: str, b64_payload: str) -> str:
    return hashlib.sha256(f"{model}\0{b64_payload}".encode("ascii")).hexdigest()


def _get_cached_vlm_caption(cache_conn: Any, cache_key: str) -> Optional[str]:
    try:
        row = cache_conn.execute(
            "SELECT caption FROM vlm_cache WHERE cache_key = ?;",
            (cache_key,),
        ).fetchone()
        return str(row[0]) if row and row[0] else None
    except Exception:
        return None


def _put_cached_vlm_caption(cache_conn: Any, cache_key: str, model: str, caption: str) -> None:
    try:
        cache_conn.execute(
            """
            INSERT INTO vlm_cache(cache_key, model, caption, created_at)
            VALUES(?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                model = excluded.model,
                caption = excluded.caption,
                created_at = excluded.created_at;
            """,
            (cache_key, model, caption, time.time()),
        )
    except Exception:
        pass


def caption_images_batch(
    items: List[Dict[str, Any]],
    model: Optional[str] = None,
    ollama_url: str = OLLAMA_BASE_URL,
    unload_embedder_fn: Optional[Callable[[], None]] = None,
    timeout: int = 90,
    budget_seconds: Optional[float] = 60.0,
    on_progress: Optional[Callable[[int, int, float], None]] = None,
    session: Optional[requests.Session] = None,
    cache_conn: Optional[Any] = None,
    num_ctx: int = 2048,
) -> List[Optional[str]]:
    """
    Caption a batch of images with Ollama VLM under strict 4GB VRAM handoff:
    1) check SQLite vlm_cache first (0 ms cache hits, no VRAM swap if all hit)
    2) unload embedder lazily before first uncached VLM call
    3) static system prompt + keep_alive for KV cache prefix reuse, num_ctx capped
    4) short-circuit immediately if Ollama is offline or VLM model is not pulled (404)
    5) evict VLM (keep_alive=0) after batch completes
    """
    if not items:
        return []

    active_model = model or os.environ.get("LOCAL_RAG_VLM_MODEL", DEFAULT_VLM_MODEL)
    sess = session or _make_ollama_session()
    results: List[Optional[str]] = [None] * len(items)
    vlm_loaded = False
    embedder_unloaded = False
    cache_dirty = False

    t_start = time.perf_counter()
    try:
        for idx, item in enumerate(items):
            if budget_seconds is not None and (time.perf_counter() - t_start) >= budget_seconds:
                break
            src = item.get("image_source")
            if src is None and item.get("pdf_path") is not None and item.get("xref") is not None:
                src = extract_pdf_image_bytes(Path(item["pdf_path"]), int(item["xref"]))
            if src is None:
                continue
            try:
                b64, _ = prepare_image_base64(src)
            except Exception:
                continue

            cache_key = _compute_vlm_cache_key(active_model, b64) if cache_conn is not None else None
            if cache_key is not None:
                cached = _get_cached_vlm_caption(cache_conn, cache_key)
                if cached:
                    results[idx] = cached
                    if on_progress is not None:
                        on_progress(idx + 1, len(items), (time.perf_counter() - t_start) * 1000.0)
                    continue

            if not embedder_unloaded and unload_embedder_fn is not None:
                unload_embedder_fn()
                embedder_unloaded = True

            context = (item.get("context") or "").strip()
            prompt = (
                f"Surrounding document context:\n{context[:400]}"
                if context
                else "Describe this image."
            )

            try:
                resp = sess.post(
                    f"{ollama_url.rstrip('/')}/api/generate",
                    json={
                        "model": active_model,
                        "system": _VLM_SYSTEM_PROMPT,
                        "prompt": prompt,
                        "images": [b64],
                        "stream": False,
                        "think": False,
                        "keep_alive": "2m",
                        "options": {
                            "temperature": 0.1,
                            "num_ctx": num_ctx,
                            "num_predict": 512,
                        },
                    },
                    timeout=timeout,
                )
            except (requests.ConnectionError, requests.Timeout):
                # Short-circuit: Ollama offline or unreachable
                break
            except requests.RequestException:
                continue

            if resp.status_code == 404:
                # Short-circuit: VLM model not pulled
                break
            if resp.status_code != 200:
                continue

            vlm_loaded = True
            text = strip_vlm_thinking(resp.json().get("response") or "")
            if text:
                results[idx] = text
                if cache_key is not None:
                    _put_cached_vlm_caption(cache_conn, cache_key, active_model, text)
                    cache_dirty = True
            if on_progress is not None:
                on_progress(idx + 1, len(items), (time.perf_counter() - t_start) * 1000.0)
    finally:
        if cache_dirty and cache_conn is not None:
            try:
                cache_conn.commit()
            except Exception:
                pass
        if vlm_loaded:
            unload_ollama_model(active_model, ollama_url=ollama_url, session=sess)

    return results


def parse_image_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    caption: Optional[str] = None,
    alt: str = "",
    context: str = "",
    page: Optional[int] = None,
    max_chars: int = 3200,
) -> CodeChunk:
    """Create a searchable image chunk from VLM caption and/or safe metadata fallback."""
    abs_path = str(path.resolve())
    size_str = ""
    try:
        img = open_safe_image(path)
        try:
            size_str = f"{img.size[0]}x{img.size[1]}"
        finally:
            img.close()
    except Exception:
        pass

    parts = [f"Image: {path.name}" + (f" ({size_str})" if size_str else "")]
    if alt:
        parts.append(f"Alt: {alt}")
    if caption:
        parts.append(f"Visual Description: {caption}")
    elif context:
        parts.append(f"Context: {context[:400]}")

    content = "\n".join(parts)
    return CodeChunk(
        file_path=rel_path,
        abs_path=abs_path,
        start_line=1,
        end_line=max(1, len(content.splitlines())),
        content=content[:max_chars],
        file_hash=file_hash,
        symbol=path.stem,
        truncated=len(content) > max_chars,
        modality="image",
        page=page,
    )
