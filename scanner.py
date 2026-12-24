import ast
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import local_rag_core as _rust_core  # Optional PyO3 Rust accelerator
except ImportError:
    _rust_core = None

DEFAULT_IGNORE_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "bower_components",
    ".venv",
    "venv",
    "env",
    ".env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "out",
    "target",
    "bin",
    "obj",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".astro",
    ".vercel",
    ".netlify",
    ".cache",
    ".parcel-cache",
    ".turbo",
    ".idea",
    ".vscode",
    ".gradle",
    ".cxx",
    ".externalNativeBuild",
    "captures",
    "coverage",
    "htmlcov",
    "site-packages",
    "python_embeded",
    "__pypackages__",
    "conda",
    "miniconda3",
    "anaconda3",
    ".conda",
    "installer_files",
    ".local_rag",
    ".system_generated",
}

DEFAULT_IGNORE_FILES: Set[str] = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lockb",
    "bun.lock",
    "Cargo.lock",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "composer.lock",
    ".DS_Store",
    "Thumbs.db",
    ".local_rag_eval.json",
    ".local_rag_ignore",
}

# Tool-private folders: never indexed, so the golden sets cannot leak answers into search.
_TOOL_DIR = Path(__file__).resolve().parent
LOCAL_RAG_PRIVATE_DIRS: Set[Path] = {(_TOOL_DIR / "data").resolve(), (_TOOL_DIR / "evals").resolve()}

DEFAULT_IGNORE_GLOBS: List[str] = [
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.map",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.so",
    "*.dll",
    "*.exe",
    "*.bin",
    "*.gguf",
    "*.safetensors",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.gif",
    "*.ico",
    "*.svg",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.7z",
    "*.mp3",
    "*.mp4",
    "*.wav",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.eot",
]

DOCUMENT_EXTENSIONS: Set[str] = {".pdf", ".docx", ".pptx", ".xlsx"}
IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg", ".webp"}
MULTIMODAL_EXTENSIONS: Set[str] = DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS

CODE_EXTENSIONS: Set[str] = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".html",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".vue",
    ".svelte",
    ".astro",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".kts",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".cs",
    ".php",
    ".rb",
    ".swift",
    ".dart",
    ".lua",
    ".r",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".sql",
    ".graphql",
    ".gql",
    ".proto",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".xml",
    ".properties",
    ".gradle",
    ".ini",
    ".cfg",
    ".conf",
    ".prisma",
    ".tf",
    ".tfvars",
    ".hcl",
    ".md",
    ".mdx",
    ".txt",
    ".dockerfile",
}

ALLOWED_SPECIAL_FILENAMES: Set[str] = {
    "dockerfile",
    "makefile",
    "procfile",
    ".env.example",
    ".env.sample",
}

ENTRY_POINT_NAMES: Set[str] = {
    "main.py",
    "app.py",
    "cli.py",
    "server.py",
    "index.py",
    "manage.py",
    "index.ts",
    "index.tsx",
    "index.js",
    "main.ts",
    "main.tsx",
    "main.js",
    "app.ts",
    "app.tsx",
    "app.js",
    "server.ts",
    "server.js",
    "main.go",
    "main.rs",
    "lib.rs",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "Cargo.toml",
    "go.mod",
    "Dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "AndroidManifest.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle.kts",
    "pom.xml",
    "Makefile",
    "schema.sql",
    "README.md",
    "INSTRUCTIONS.md",
}

BRACE_EXTENSIONS: Set[str] = {
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".kt",
    ".kts",
    ".java",
    ".cs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".go",
    ".rs",
    ".php",
    ".swift",
    ".dart",
}

_DECL_PATTERNS: List[re.Pattern] = [
    re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_]\w*)\s*=>"),
    re.compile(r"^\s*(?:exports|module\.exports)\.([A-Za-z_]\w*)\s*="),
    re.compile(r"^\s*(?:public|private|protected|internal|open|abstract|final|sealed|data|suspend|override|static|\s)*\b(?:class|interface|object|enum|struct|trait|impl)\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:public|private|protected|internal|override|suspend|inline|static|\s)*\bfun\s+(?:<[^>]+>\s*)?([A-Za-z_]\w*)\s*\("),
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\("),
]

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")
_SQL_CREATE_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|INDEX|FUNCTION|TRIGGER|PROCEDURE)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"`]+)",
    re.IGNORECASE,
)
_XML_TAG_OPEN_RE = re.compile(r"^\s*<([A-Za-z_][\w:.-]*)(?:\s|>|$)")


@dataclass
class CodeChunk:
    file_path: str          # Relative path from repo root (POSIX style)
    abs_path: str           # Absolute filesystem path
    start_line: int         # 1-based inclusive start line
    end_line: int           # 1-based inclusive end line
    content: str            # Raw code snippet
    file_hash: str          # SHA-256 of the entire file
    symbol: str = ""        # Structural symbol name (function/class/section)
    truncated: bool = False  # True when content was cut by max_chars (text lost)
    modality: str = "code"  # code | doc | table | equation | image
    page: Optional[int] = None  # 1-based page/slide/sheet number for documents


@dataclass
class ScannedFile:
    rel_path: str
    abs_path: str
    ext: str
    size_bytes: int
    line_count: int
    file_hash: str
    content: str
    is_entry_point: bool
    mtime: float = 0.0


@dataclass
class RepoScanResult:
    repo_root: str
    files: List[ScannedFile] = field(default_factory=list)
    chunks: List[CodeChunk] = field(default_factory=list)
    language_counts: Dict[str, int] = field(default_factory=dict)
    skipped_count: int = 0
    # reason -> relative paths. Reasons: ignored, unsupported_ext, empty, too_large, binary, read_error
    skipped: Dict[str, List[str]] = field(default_factory=dict)

    def record_skip(self, reason: str, rel_path: str) -> None:
        self.skipped_count += 1
        self.skipped.setdefault(reason, []).append(rel_path)


def load_gitignore_patterns(repo_root: Path) -> List[str]:
    patterns: List[str] = []
    for ignore_name in (".gitignore", ".local_rag_ignore"):
        ignore_path = repo_root / ignore_name
        if ignore_path.is_file():
            try:
                for raw_line in ignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or line.startswith("!"):
                        continue
                    patterns.append(line.rstrip("/"))
            except OSError:
                pass
    return patterns


def is_ignored(rel_posix: str, name: str, gitignore_patterns: List[str]) -> bool:
    lower_name = name.lower()
    if lower_name in ALLOWED_SPECIAL_FILENAMES:
        return False
    if name in DEFAULT_IGNORE_FILES:
        return True
    for pat in DEFAULT_IGNORE_GLOBS:
        if fnmatch.fnmatch(lower_name, pat):
            return True
    for pat in gitignore_patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(rel_posix, f"*/{pat}"):
            return True
    return False


def is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _sliding_line_chunks(
    lines: List[str],
    rel_path: str,
    abs_path: str,
    file_hash: str,
    base_line: int = 1,
    max_lines: int = 65,
    overlap_lines: int = 15,
    max_chars: int = 2400,
    symbol: str = "",
) -> List[CodeChunk]:
    if not lines:
        return []

    chunks: List[CodeChunk] = []
    n = len(lines)
    start = 0

    while start < n:
        end = min(start + max_lines, n)
        snippet_lines = lines[start:end]
        snippet = "\n".join(snippet_lines)

        while len(snippet) > max_chars and (end - start) > 10:
            end -= 5
            snippet_lines = lines[start:end]
            snippet = "\n".join(snippet_lines)

        if len(snippet) > max_chars:
            for offset in range(0, len(snippet), max_chars):
                part = snippet[offset : offset + max_chars]
                if part.strip():
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            abs_path=abs_path,
                            start_line=base_line + start,
                            end_line=base_line + end - 1,
                            content=part,
                            file_hash=file_hash,
                            symbol=symbol,
                            truncated=False,
                        )
                    )
        elif snippet.strip():
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    abs_path=abs_path,
                    start_line=base_line + start,
                    end_line=base_line + end - 1,
                    content=snippet,
                    file_hash=file_hash,
                    symbol=symbol,
                    truncated=False,
                )
            )

        if end >= n:
            break
        step = max(1, (end - start) - overlap_lines)
        start += step

    return chunks


def _emit_block(
    lines: List[str],
    start_idx: int,
    end_idx: int,
    symbol: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> List[CodeChunk]:
    block_lines = lines[start_idx:end_idx]
    snippet = "\n".join(block_lines)
    if not snippet.strip():
        return []
    if len(block_lines) <= max_block_lines and len(snippet) <= max_chars:
        return [
            CodeChunk(
                file_path=rel_path,
                abs_path=abs_path,
                start_line=start_idx + 1,
                end_line=end_idx,
                content=snippet,
                file_hash=file_hash,
                symbol=symbol,
            )
        ]
    return _sliding_line_chunks(
        block_lines,
        rel_path=rel_path,
        abs_path=abs_path,
        file_hash=file_hash,
        base_line=start_idx + 1,
        max_lines=max_block_lines,
        overlap_lines=overlap_lines,
        max_chars=max_chars,
        symbol=symbol,
    )


def _node_span(node: ast.AST) -> Tuple[int, int]:
    start = node.lineno
    if getattr(node, "decorator_list", None):
        start = min(start, *(d.lineno for d in node.decorator_list))
    end = getattr(node, "end_lineno", None) or start
    return start - 1, end


def _chunk_python_ast(
    lines: List[str],
    content: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> Optional[List[CodeChunk]]:
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    spans: List[Tuple[int, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s, e = _node_span(node)
            spans.append((s, e, f"def {node.name}"))
        elif isinstance(node, ast.ClassDef):
            cs, ce = _node_span(node)
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if (ce - cs) > max_block_lines and methods:
                m_cursor = cs
                for m in methods:
                    ms, me = _node_span(m)
                    if ms > m_cursor:
                        spans.append((m_cursor, ms, f"class {node.name}"))
                    spans.append((ms, me, f"def {node.name}.{m.name}"))
                    m_cursor = max(m_cursor, me)
                if m_cursor < ce:
                    spans.append((m_cursor, ce, f"class {node.name}"))
            else:
                spans.append((cs, ce, f"class {node.name}"))

    if not spans:
        return None

    spans.sort(key=lambda s: s[0])
    chunks: List[CodeChunk] = []
    cursor = 0
    for s_idx, e_idx, sym in spans:
        if s_idx > cursor:
            chunks.extend(
                _emit_block(
                    lines, cursor, s_idx, "module",
                    rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
                )
            )
        chunks.extend(
            _emit_block(
                lines, s_idx, e_idx, sym,
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
        cursor = max(cursor, e_idx)

    if cursor < len(lines):
        chunks.extend(
            _emit_block(
                lines, cursor, len(lines), "module",
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    return chunks or None


def _match_declaration(line: str) -> Optional[str]:
    for pat in _DECL_PATTERNS:
        m = pat.match(line)
        if m:
            return m.group(1)
    return None


def _count_code_braces(line: str, in_block_comment: bool) -> Tuple[int, int, bool]:
    """Count { and } outside // comments, /* */ block comments, and string literals."""
    opens = 0
    closes = 0
    quote: Optional[str] = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_block_comment:
            if ch == "*" and i + 1 < n and line[i + 1] == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                break
            if nxt == "*":
                in_block_comment = True
                i += 2
                continue
        if ch in ("'", '"', "`"):
            quote = ch
        elif ch == "{":
            opens += 1
        elif ch == "}":
            closes += 1
        i += 1
    return opens, closes, in_block_comment


def _chunk_brace_blocks(
    lines: List[str],
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> Optional[List[CodeChunk]]:
    n = len(lines)
    spans: List[Tuple[int, int, str]] = []
    i = 0
    depth = 0
    in_comment = False

    while i < n:
        line = lines[i]
        opens, closes, next_comment = _count_code_braces(line, in_comment)
        sym = _match_declaration(line) if (depth <= 1 and not in_comment) else None
        in_comment = next_comment
        if sym and opens > 0:
            start = i
            local_depth = opens - closes
            j = i + 1
            while j < n and local_depth > 0:
                o2, c2, in_comment = _count_code_braces(lines[j], in_comment)
                local_depth += o2 - c2
                j += 1
            spans.append((start, j, sym))
            i = j
            depth = 0
            continue
        depth = max(0, depth + opens - closes)
        i += 1

    if not spans:
        return None

    chunks: List[CodeChunk] = []
    cursor = 0
    for s_idx, e_idx, sym in spans:
        if s_idx > cursor:
            chunks.extend(
                _emit_block(
                    lines, cursor, s_idx, "header",
                    rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
                )
            )
        chunks.extend(
            _emit_block(
                lines, s_idx, e_idx, sym,
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
        cursor = max(cursor, e_idx)

    if cursor < n:
        chunks.extend(
            _emit_block(
                lines, cursor, n, "module",
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    return chunks or None


def _chunk_markdown(
    lines: List[str],
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> Optional[List[CodeChunk]]:
    headings: List[Tuple[int, str]] = []
    for idx, line in enumerate(lines):
        m = _MD_HEADING_RE.match(line)
        if m:
            headings.append((idx, m.group(2).strip()[:60]))
    if len(headings) < 2:
        return None

    chunks: List[CodeChunk] = []
    if headings[0][0] > 0:
        chunks.extend(
            _emit_block(
                lines, 0, headings[0][0], "frontmatter",
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    for idx, (s_idx, sym) in enumerate(headings):
        e_idx = headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
        chunks.extend(
            _emit_block(
                lines, s_idx, e_idx, sym,
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    return chunks or None


def _chunk_sql(
    lines: List[str],
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> Optional[List[CodeChunk]]:
    starts: List[Tuple[int, str]] = []
    for idx, line in enumerate(lines):
        m = _SQL_CREATE_RE.match(line)
        if m:
            starts.append((idx, m.group(1).strip('"`')))
    if len(starts) < 2:
        return None

    chunks: List[CodeChunk] = []
    if starts[0][0] > 0:
        chunks.extend(
            _emit_block(
                lines, 0, starts[0][0], "sql_header",
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    for idx, (s_idx, sym) in enumerate(starts):
        e_idx = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
        chunks.extend(
            _emit_block(
                lines, s_idx, e_idx, sym,
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    return chunks or None


def _chunk_xml(
    lines: List[str],
    rel_path: str,
    abs_path: str,
    file_hash: str,
    max_block_lines: int,
    overlap_lines: int,
    max_chars: int,
) -> Optional[List[CodeChunk]]:
    if len(lines) <= max_block_lines:
        return _emit_block(
            lines, 0, len(lines), Path(rel_path).stem,
            rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
        ) or None

    starts: List[Tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if line.startswith("    <") and not line.startswith("    </") and not line.startswith("    <!--"):
            m = _XML_TAG_OPEN_RE.match(line)
            if m:
                starts.append((idx, m.group(1)))
    if len(starts) < 2:
        return None

    chunks: List[CodeChunk] = []
    if starts[0][0] > 0:
        chunks.extend(
            _emit_block(
                lines, 0, starts[0][0], "xml_root",
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    for idx, (s_idx, sym) in enumerate(starts):
        e_idx = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
        chunks.extend(
            _emit_block(
                lines, s_idx, e_idx, sym,
                rel_path, abs_path, file_hash, max_block_lines, overlap_lines, max_chars,
            )
        )
    return chunks or None


def chunk_file_content(
    rel_path: str,
    abs_path: str,
    content: str,
    file_hash: str,
    max_lines: int = 65,
    overlap_lines: int = 15,
    max_chars: int = 2400,
    ext: str = "",
) -> List[CodeChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    file_ext = (ext or Path(rel_path).suffix).lower()
    struct_max_lines = max(max_lines, 80)

    structural: Optional[List[CodeChunk]] = None
    if file_ext == ".py":
        structural = _chunk_python_ast(
            lines, content, rel_path, abs_path, file_hash, struct_max_lines, overlap_lines, max_chars
        )
    elif file_ext in BRACE_EXTENSIONS:
        structural = _chunk_brace_blocks(
            lines, rel_path, abs_path, file_hash, struct_max_lines, overlap_lines, max_chars
        )
    elif file_ext in {".md", ".mdx"} and len(lines) > max_lines:
        structural = _chunk_markdown(
            lines, rel_path, abs_path, file_hash, struct_max_lines, overlap_lines, max_chars
        )
    elif file_ext == ".sql" and len(lines) > max_lines:
        structural = _chunk_sql(
            lines, rel_path, abs_path, file_hash, struct_max_lines, overlap_lines, max_chars
        )
    elif file_ext == ".xml":
        structural = _chunk_xml(
            lines, rel_path, abs_path, file_hash, struct_max_lines, overlap_lines, max_chars
        )

    if structural:
        result_chunks = structural
    else:
        result_chunks = _sliding_line_chunks(
            lines,
            rel_path=rel_path,
            abs_path=abs_path,
            file_hash=file_hash,
            max_lines=max_lines,
            overlap_lines=overlap_lines,
            max_chars=max_chars,
        )

    if file_ext in {".md", ".mdx"}:
        try:
            from multimodal import extract_markdown_multimodal_chunks

            doc_parent = Path(abs_path).parent
            mm_chunks, img_refs = extract_markdown_multimodal_chunks(
                content=content,
                rel_path=rel_path,
                abs_path=abs_path,
                file_hash=file_hash,
                repo_root=doc_parent,
                max_chars=max_chars,
            )
            if mm_chunks:
                result_chunks.extend(mm_chunks)
            for img_idx, ref in enumerate(img_refs, 1):
                img_path = Path(ref["image_path"])
                try:
                    rel_img = img_path.relative_to(doc_parent).as_posix()
                except ValueError:
                    rel_img = img_path.name
                parts = [f"Linked Image: {rel_img}"]
                if ref.get("alt"):
                    parts.append(f"Alt: {ref['alt']}")
                if ref.get("context"):
                    parts.append(f"Context: {ref['context']}")
                body = "\n".join(parts)
                result_chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        abs_path=abs_path,
                        start_line=int(ref.get("line", 1)),
                        end_line=int(ref.get("line", 1)),
                        content=body[:max_chars],
                        file_hash=file_hash,
                        symbol=f"md_img_{img_idx}",
                        truncated=len(body) > max_chars,
                        modality="image",
                    )
                )
        except Exception:
            pass

    return result_chunks


def _scan_multimodal_file(
    fpath: Path,
    rel_posix: str,
    ext: str,
    existing_hashes: Optional[Dict[str, str]] = None,
    existing_stats: Optional[Dict[str, Tuple[int, Optional[float]]]] = None,
) -> Tuple[Optional[Tuple[ScannedFile, List[CodeChunk]]], Optional[str]]:
    from multimodal import (
        MAX_BINARY_FILE_BYTES,
        parse_docx_file,
        parse_image_file,
        parse_pdf_file,
        parse_pptx_file,
        parse_xlsx_file,
    )

    try:
        stat = fpath.stat()
        if stat.st_size == 0:
            return None, "empty"
        if stat.st_size > MAX_BINARY_FILE_BYTES:
            return None, "too_large"
        # Fast stat skip: unchanged (size, mtime) with known hash -> skip read & parse completely
        if existing_hashes and existing_stats and rel_posix in existing_hashes:
            cached = existing_stats.get(rel_posix)
            if (
                cached is not None
                and cached[1] is not None
                and cached[0] == stat.st_size
                and abs(cached[1] - stat.st_mtime) < 1e-3
            ):
                scanned = ScannedFile(
                    rel_path=rel_posix,
                    abs_path=str(fpath),
                    ext=ext,
                    size_bytes=stat.st_size,
                    line_count=0,
                    file_hash=existing_hashes[rel_posix],
                    content="",
                    is_entry_point=False,
                    mtime=stat.st_mtime,
                )
                return (scanned, []), None
        raw_bytes = fpath.read_bytes()
    except OSError:
        return None, "read_error"

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    # Hash-matched skip: avoid expensive PDF/Office parsing when content is identical
    if existing_hashes and existing_hashes.get(rel_posix) == file_hash:
        scanned = ScannedFile(
            rel_path=rel_posix,
            abs_path=str(fpath),
            ext=ext,
            size_bytes=stat.st_size,
            line_count=0,
            file_hash=file_hash,
            content="",
            is_entry_point=False,
            mtime=stat.st_mtime,
        )
        return (scanned, []), None

    try:
        if ext == ".pdf":
            chunks, _ = parse_pdf_file(fpath, rel_posix, file_hash)
        elif ext == ".docx":
            chunks = parse_docx_file(fpath, rel_posix, file_hash)
        elif ext == ".pptx":
            chunks = parse_pptx_file(fpath, rel_posix, file_hash)
        elif ext == ".xlsx":
            chunks = parse_xlsx_file(fpath, rel_posix, file_hash)
        elif ext in IMAGE_EXTENSIONS:
            chunks = [parse_image_file(fpath, rel_posix, file_hash)]
        else:
            return None, "unsupported_ext"
    except ValueError:
        return None, "read_error"
    except Exception:
        return None, "read_error"

    if not chunks:
        return None, "empty"

    scanned = ScannedFile(
        rel_path=rel_posix,
        abs_path=str(fpath),
        ext=ext,
        size_bytes=stat.st_size,
        line_count=sum(max(1, c.end_line) for c in chunks),
        file_hash=file_hash,
        content="",
        is_entry_point=False,
        mtime=stat.st_mtime,
    )
    return (scanned, chunks), None


def scan_single_file(
    root: Path,
    fpath: Path,
    gitignore_patterns: List[str],
    max_file_size_bytes: int = 350 * 1024,
    max_lines_per_chunk: int = 65,
    overlap_lines: int = 15,
    existing_hashes: Optional[Dict[str, str]] = None,
    existing_stats: Optional[Dict[str, Tuple[int, Optional[float]]]] = None,
) -> Tuple[Optional[Tuple[ScannedFile, List[CodeChunk]]], Optional[str]]:
    """Returns ((scanned, chunks), None) on success or (None, skip_reason) on skip."""
    if not fpath.is_file():
        return None, "read_error"
    fname = fpath.name
    try:
        rel_posix = fpath.relative_to(root).as_posix()
    except ValueError:
        return None, "read_error"

    if is_ignored(rel_posix, fname, gitignore_patterns):
        return None, "ignored"

    ext = fpath.suffix.lower()
    if ext in MULTIMODAL_EXTENSIONS:
        return _scan_multimodal_file(
            fpath, rel_posix, ext, existing_hashes=existing_hashes, existing_stats=existing_stats
        )
    if ext not in CODE_EXTENSIONS and fname.lower() not in ALLOWED_SPECIAL_FILENAMES:
        return None, "unsupported_ext"

    is_entry = fname in ENTRY_POINT_NAMES or fname.lower() in {n.lower() for n in ENTRY_POINT_NAMES}
    try:
        stat = fpath.stat()
        if stat.st_size == 0:
            return None, "empty"
        if stat.st_size > max_file_size_bytes:
            return None, "too_large"
        if existing_hashes and existing_stats and rel_posix in existing_hashes:
            cached = existing_stats.get(rel_posix)
            if (
                cached is not None
                and cached[1] is not None
                and cached[0] == stat.st_size
                and abs(cached[1] - stat.st_mtime) < 1e-3
            ):
                scanned = ScannedFile(
                    rel_path=rel_posix,
                    abs_path=str(fpath),
                    ext=ext or fname.lower(),
                    size_bytes=stat.st_size,
                    line_count=0,
                    file_hash=existing_hashes[rel_posix],
                    content="",
                    is_entry_point=is_entry,
                    mtime=stat.st_mtime,
                )
                return (scanned, []), None
        raw_bytes = fpath.read_bytes()
        if is_binary_bytes(raw_bytes[:2048]):
            return None, "binary"
    except OSError:
        return None, "read_error"

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    if existing_hashes and existing_hashes.get(rel_posix) == file_hash:
        scanned = ScannedFile(
            rel_path=rel_posix,
            abs_path=str(fpath),
            ext=ext or fname.lower(),
            size_bytes=stat.st_size,
            line_count=0,
            file_hash=file_hash,
            content="",
            is_entry_point=is_entry,
            mtime=stat.st_mtime,
        )
        return (scanned, []), None

    text = raw_bytes.decode("utf-8", errors="replace")
    line_count = len(text.splitlines())

    scanned = ScannedFile(
        rel_path=rel_posix,
        abs_path=str(fpath),
        ext=ext or fname.lower(),
        size_bytes=stat.st_size,
        line_count=line_count,
        file_hash=file_hash,
        content=text,
        is_entry_point=is_entry,
        mtime=stat.st_mtime,
    )
    chunks = chunk_file_content(
        rel_path=rel_posix,
        abs_path=str(fpath),
        content=text,
        file_hash=file_hash,
        max_lines=max_lines_per_chunk,
        overlap_lines=overlap_lines,
        ext=ext,
    )
    return (scanned, chunks), None


def scan_specific_files(
    repo_path: str,
    rel_paths: List[str],
    max_file_size_bytes: int = 350 * 1024,
    max_lines_per_chunk: int = 65,
    overlap_lines: int = 15,
) -> RepoScanResult:
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {root}")

    gitignore_patterns = load_gitignore_patterns(root)
    result = RepoScanResult(repo_root=str(root))

    for rel in rel_paths:
        fpath = (root / rel).resolve()
        if any(d == fpath or d in fpath.parents for d in LOCAL_RAG_PRIVATE_DIRS):
            result.record_skip("ignored", rel)
            continue
        item, reason = scan_single_file(
            root, fpath, gitignore_patterns, max_file_size_bytes, max_lines_per_chunk, overlap_lines
        )
        if item is None:
            result.record_skip(reason or "read_error", rel)
            continue
        scanned, chunks = item
        result.files.append(scanned)
        result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
        result.chunks.extend(chunks)

    return result


def scan_repository(
    repo_path: str,
    max_file_size_bytes: int = 350 * 1024,
    max_lines_per_chunk: int = 65,
    overlap_lines: int = 15,
    existing_hashes: Optional[Dict[str, str]] = None,
    existing_stats: Optional[Dict[str, Tuple[int, Optional[float]]]] = None,
) -> RepoScanResult:
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {root}")

    gitignore_patterns = load_gitignore_patterns(root)
    result = RepoScanResult(repo_root=str(root))

    root_str = str(root)
    check_private = any(d == root or root in d.parents for d in LOCAL_RAG_PRIVATE_DIRS)
    private_norm = {os.path.normcase(str(d)) for d in LOCAL_RAG_PRIVATE_DIRS} if check_private else set()

    candidates: List[Tuple[str, Path, str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root_str):
        rel_dir = os.path.relpath(dirpath, root_str).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            if d in DEFAULT_IGNORE_DIRS or d.startswith(".venv"):
                continue
            if check_private and os.path.normcase(os.path.join(dirpath, d)) in private_norm:
                continue
            rel_sub = f"{rel_dir}/{d}" if rel_dir else d
            if is_ignored(rel_sub, d, gitignore_patterns):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel_posix = f"{rel_dir}/{fname}" if rel_dir else fname
            if is_ignored(rel_posix, fname, gitignore_patterns):
                result.record_skip("ignored", rel_posix)
                continue
            _, ext_raw = os.path.splitext(fname)
            ext = ext_raw.lower()
            if (
                ext not in CODE_EXTENSIONS
                and ext not in MULTIMODAL_EXTENSIONS
                and fname.lower() not in ALLOWED_SPECIAL_FILENAMES
            ):
                result.record_skip("unsupported_ext", rel_posix)
                continue
            candidates.append((rel_posix, Path(dirpath, fname), ext, fname))

    text_candidates = [c for c in candidates if c[2] not in MULTIMODAL_EXTENSIONS]
    mm_candidates = [c for c in candidates if c[2] in MULTIMODAL_EXTENSIONS]
    max_workers = min(8, os.cpu_count() or 4)

    if _rust_core is not None and text_candidates:
        entry_lower = {n.lower() for n in ENTRY_POINT_NAMES}
        to_read_rust: List[Tuple[str, Path, str, str, float]] = []
        for rel_posix, fpath, ext, fname in text_candidates:
            try:
                st = fpath.stat()
            except OSError:
                result.record_skip("read_error", rel_posix)
                continue
            if existing_hashes and existing_stats and rel_posix in existing_hashes:
                cached = existing_stats.get(rel_posix)
                if (
                    cached is not None
                    and cached[1] is not None
                    and cached[0] == st.st_size
                    and abs(cached[1] - st.st_mtime) < 1e-3
                ):
                    scanned = ScannedFile(
                        rel_path=rel_posix,
                        abs_path=str(fpath),
                        ext=ext or fname.lower(),
                        size_bytes=st.st_size,
                        line_count=0,
                        file_hash=existing_hashes[rel_posix],
                        content="",
                        is_entry_point=(fname in ENTRY_POINT_NAMES or fname.lower() in entry_lower),
                        mtime=st.st_mtime,
                    )
                    result.files.append(scanned)
                    result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
                    continue
            to_read_rust.append((rel_posix, fpath, ext, fname, st.st_mtime))

        rust_rows = (
            _rust_core.read_and_hash_files([str(c[1]) for c in to_read_rust], max_file_size_bytes)
            if to_read_rust
            else []
        )
        for (rel_posix, fpath, ext, fname, mtime), (status, size_bytes, file_hash, text) in zip(
            to_read_rust, rust_rows
        ):
            if status != "ok":
                result.record_skip(status, rel_posix)
                continue
            is_entry = fname in ENTRY_POINT_NAMES or fname.lower() in entry_lower
            if existing_hashes and existing_hashes.get(rel_posix) == file_hash:
                scanned = ScannedFile(
                    rel_path=rel_posix,
                    abs_path=str(fpath),
                    ext=ext or fname.lower(),
                    size_bytes=int(size_bytes),
                    line_count=0,
                    file_hash=file_hash,
                    content="",
                    is_entry_point=is_entry,
                    mtime=mtime,
                )
                result.files.append(scanned)
                result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
                continue
            scanned = ScannedFile(
                rel_path=rel_posix,
                abs_path=str(fpath),
                ext=ext or fname.lower(),
                size_bytes=int(size_bytes),
                line_count=len(text.splitlines()),
                file_hash=file_hash,
                content=text,
                is_entry_point=is_entry,
                mtime=mtime,
            )
            chunks = chunk_file_content(
                rel_path=rel_posix,
                abs_path=str(fpath),
                content=text,
                file_hash=file_hash,
                max_lines=max_lines_per_chunk,
                overlap_lines=overlap_lines,
                ext=ext,
            )
            result.files.append(scanned)
            result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
            result.chunks.extend(chunks)
    elif text_candidates:
        def _scan_text_item(c: Tuple[str, Path, str, str]):
            return c[0], scan_single_file(
                root,
                c[1],
                gitignore_patterns,
                max_file_size_bytes,
                max_lines_per_chunk,
                overlap_lines,
                existing_hashes=existing_hashes,
                existing_stats=existing_stats,
            )

        if len(text_candidates) >= 8 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                text_results = list(pool.map(_scan_text_item, text_candidates))
        else:
            text_results = [_scan_text_item(c) for c in text_candidates]

        for rel_posix, (item, reason) in text_results:
            if item is None:
                result.record_skip(reason or "read_error", rel_posix)
                continue
            scanned, chunks = item
            result.files.append(scanned)
            result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
            result.chunks.extend(chunks)

    if mm_candidates:
        def _scan_mm_item(c: Tuple[str, Path, str, str]):
            return c[0], _scan_multimodal_file(
                c[1],
                c[0],
                c[2],
                existing_hashes=existing_hashes,
                existing_stats=existing_stats,
            )

        if len(mm_candidates) >= 4 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                mm_results = list(pool.map(_scan_mm_item, mm_candidates))
        else:
            mm_results = [_scan_mm_item(c) for c in mm_candidates]

        for rel_posix, (item, reason) in mm_results:
            if item is None:
                result.record_skip(reason or "read_error", rel_posix)
                continue
            scanned, chunks = item
            result.files.append(scanned)
            result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1
            result.chunks.extend(chunks)

    return result
