import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import requests

from indexer import OLLAMA_BASE_URL, SearchHit, get_http_session, unload_cached_embedder
from scanner import RepoScanResult, scan_repository

DEFAULT_OLLAMA_LLM = os.environ.get("LOCAL_RAG_LLM_MODEL", "hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M")


def strip_thinking_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return cleaned.strip()


def resolve_ollama_model(
    preferred: str = DEFAULT_OLLAMA_LLM,
    ollama_url: str = OLLAMA_BASE_URL,
) -> str:
    try:
        resp = get_http_session().get(f"{ollama_url.rstrip('/')}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if preferred in models:
                return preferred
            for m in models:
                low = m.lower()
                if "qwen3.5-4b" in low and "-vl" not in low:
                    return m
            for m in models:
                low = m.lower()
                if ("qwen3.5" in low or "qwen3" in low) and "-vl" not in low:
                    return m
            if models:
                return models[0]
    except Exception:
        pass
    return preferred


def call_ollama_chat(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_OLLAMA_LLM,
    ollama_url: str = OLLAMA_BASE_URL,
    num_ctx: int = 4096,
    max_tokens: int = 600,
) -> str:
    # Free Stage 1 embedder VRAM before loading Stage 2 LLM on 4GB GPUs
    unload_cached_embedder()
    resolved_model = resolve_ollama_model(model, ollama_url)
    payload = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "2m",
        "options": {
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
            "temperature": 0.2,
            "top_p": 0.9,
        },
    }
    resp = get_http_session().post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json=payload,
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data.get("message", {}).get("content", "")
    return strip_thinking_tags(content)


def summarize_search_hits(
    query: str,
    hits: List[SearchHit],
    model: str = DEFAULT_OLLAMA_LLM,
    ollama_url: str = OLLAMA_BASE_URL,
) -> str:
    if not hits:
        return "No matching code chunks were found in the repository."

    context_blocks: List[str] = []
    total_chars = 0
    max_total_chars = 9500
    for i, hit in enumerate(hits, 1):
        snippet = hit.content
        if len(snippet) > 1400:
            snippet = snippet[:1400] + "\n... [truncated]"
        mod_bits = []
        if hit.modality != "code":
            mod_bits.append(hit.modality)
        if hit.page is not None:
            mod_bits.append(f"p.{hit.page}")
        mod_tag = f" [{' | '.join(mod_bits)}]" if mod_bits else ""
        block = (
            f"###Match #{i}: `{hit.file_path}`{mod_tag} (Lines {hit.start_line}-{hit.end_line}, Score: {hit.hybrid_score})\n"
            f"```\n{snippet}\n```"
        )
        if context_blocks and (total_chars + len(block)) > max_total_chars:
            break
        context_blocks.append(block)
        total_chars += len(block)

    joined_context = "\n\n".join(context_blocks)
    system_prompt = (
        "You are a concise, accurate local codebase assistant. "
        "Answer the developer's query using ONLY the retrieved code snippets below. "
        "Always cite exact file paths and line numbers (e.g., `path/to/file.py:10-45`), "
        "name the key functions/classes involved, and keep your explanation brief and direct."
    )
    user_prompt = (
        f"Developer Query: {query}\n\n"
        f"Retrieved Code Snippets:\n{joined_context}\n\n"
        "Provide a clear, structured summary answering the query with file and line references."
    )

    try:
        return call_ollama_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            ollama_url=ollama_url,
        )
    except requests.ConnectionError:
        return f"*(Ollama daemon is offline — showing top {len(hits)} retrieved code chunks directly)*\n\n{joined_context}"
    except requests.Timeout:
        return f"*(Ollama request timed out — showing top {len(hits)} retrieved code chunks directly)*\n\n{joined_context}"
    except Exception as exc:
        return f"*(Ollama summarization failed: {exc} — showing top {len(hits)} retrieved code chunks directly)*\n\n{joined_context}"


def build_compact_tree(scan: RepoScanResult, max_files: int = 80) -> str:
    lines: List[str] = []
    for idx, f in enumerate(scan.files):
        if idx >= max_files:
            lines.append(f"... and {len(scan.files) - max_files} more files")
            break
        badge = " [ENTRY]" if f.is_entry_point else ""
        lines.append(f"- `{f.rel_path}` ({f.line_count} lines){badge}")
    return "\n".join(lines)


def generate_project_map(
    repo_path: str,
    output_path: Optional[str] = None,
    model: str = DEFAULT_OLLAMA_LLM,
    ollama_url: str = OLLAMA_BASE_URL,
) -> str:
    scan = scan_repository(repo_path)
    repo_name = Path(scan.repo_root).name

    lang_summary = ", ".join(
        f"`{ext}` ({count})"
        for ext, count in sorted(scan.language_counts.items(), key=lambda x: x[1], reverse=True)
    )
    file_tree_str = build_compact_tree(scan)

    # Gather previews of entry-point files (or top files if no explicit entry points)
    entry_files = [f for f in scan.files if f.is_entry_point]
    if not entry_files:
        entry_files = scan.files[:5]
    else:
        entry_files = entry_files[:6]

    previews: List[str] = []
    for ef in entry_files:
        head_lines = "\n".join(ef.content.splitlines()[:35])
        if len(head_lines) > 1000:
            head_lines = head_lines[:1000] + "\n..."
        previews.append(f"#### `{ef.rel_path}`\n```\n{head_lines}\n```")

    previews_block = "\n\n".join(previews)

    system_prompt = (
        "You are a software architect generating a compact `PROJECT_MAP.md` for an AI coding assistant. "
        "Be factual, concise, and token-efficient. Output clean Markdown with sections: "
        "1. Overview & Purpose, 2. Tech Stack & Runtime, 3. Key Entry Points & Modules, 4. Architecture & Data Flow."
    )
    user_prompt = (
        f"Repository Name: {repo_name}\n"
        f"Repository Root: {scan.repo_root}\n"
        f"Total Files: {len(scan.files)} ({lang_summary})\n\n"
        f"File Inventory:\n{file_tree_str}\n\n"
        f"Key File Previews:\n{previews_block}\n\n"
        "Generate a concise architectural summary for PROJECT_MAP.md."
    )

    try:
        llm_summary = call_ollama_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            ollama_url=ollama_url,
            max_tokens=1000,
        )
    except Exception:
        llm_summary = (
            "*(Ollama daemon is offline — showing deterministic entry-point previews)*\n\n"
            + previews_block
        )

    final_md = (
        f"# Project Map: {repo_name}\n\n"
        f"> **Auto-generated by Local RAG** (`jina-embeddings-v2-base-code` + `Qwen3.5-4B-GGUF`)\n"
        f"> **Root:** `{scan.repo_root}` | **Files Indexed:** {len(scan.files)} | **Chunks:** {len(scan.chunks)}\n"
        f"> **Languages:** {lang_summary or 'N/A'}\n\n"
        f"## File Inventory\n\n"
        f"{file_tree_str}\n\n"
        f"## Architectural Summary\n\n"
        f"{llm_summary}\n"
    )

    if output_path:
        try:
            out_file = Path(output_path).resolve()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(final_md, encoding="utf-8")
        except PermissionError:
            import tempfile
            fallback = Path(tempfile.gettempdir()) / Path(output_path).name
            fallback.write_text(final_md, encoding="utf-8")

    return final_md
