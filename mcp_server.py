import json
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from evaluator import evaluate_repository
from indexer import (
    _get_cached_embedder,
    clean_caches,
    compute_coverage,
    index_repository,
    list_caches,
    search_repository,
)
from summarizer import generate_project_map, summarize_search_hits
from telemetry import log_event

SERVER_INFO = {
    "name": "local-rag",
    "version": "2.3.0",
}

MCP_EMBED_BUDGET_SECONDS = 45.0
MCP_SEARCH_EMBED_BUDGET_SECONDS = 30.0
MCP_MAX_FILES_GUARD = 5000


def _start_background_warmup() -> Optional[threading.Thread]:
    """Pre-warm the default embedder on a daemon thread so first tool calls avoid cold-start stalls."""
    if os.environ.get("LOCAL_RAG_DISABLE_WARMUP", "0") == "1":
        return None

    def _warm() -> None:
        try:
            _get_cached_embedder("auto")._ensure_ready()
        except Exception:
            pass

    t = threading.Thread(target=_warm, name="local-rag-warmup", daemon=True)
    t.start()
    return t

TOOLS = [
    {
        "name": "local_rag_index",
        "description": "Scan and index a local repository using Jina Code Embeddings (incremental SQLite vector cache).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository to index.",
                },
                "force": {
                    "type": "boolean",
                    "description": "Force full re-indexing ignoring cached file hashes.",
                    "default": False,
                },
                "enable_vlm": {
                    "type": "boolean",
                    "description": "Caption images via local Ollama VLM (default False to stay within MCP timeout; capped at 45s).",
                    "default": False,
                },
                "allow_large_repo": {
                    "type": "boolean",
                    "description": "Allow indexing repositories exceeding the 5,000-file safety guard (checkpointed in 45s slices).",
                    "default": False,
                },
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "local_rag_search",
        "description": "Stage 1 (Preferred for coding agents): Fast semantic + BM25 hybrid code search returning exact file paths, symbols, line ranges, and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
                "query": {
                    "type": "string",
                    "description": "Natural language or code identifier query.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top snippets to return (default: 5).",
                    "default": 5,
                },
                "modality": {
                    "type": "string",
                    "enum": ["code", "doc", "table", "equation", "image"],
                    "description": "Optional modality filter (code, doc, table, equation, image).",
                },
                "path_prefix": {
                    "type": "string",
                    "description": "Optional relative folder or file prefix to scope search results (e.g. 'src/api' or 'Pertemuan_5').",
                },
                "auto_index": {
                    "type": "boolean",
                    "description": "Auto-sync incremental changes before searching (default True; set False for instant read-only follow-up searches).",
                    "default": True,
                },
            },
            "required": ["repo_path", "query"],
        },
    },
    {
        "name": "local_rag_read_range",
        "description": "Read a specific 1-based line range from a file inside the repository without loading the whole file (use after local_rag_search to inspect surrounding context).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
                "file_path": {
                    "type": "string",
                    "description": "Relative path from repo_path (or absolute path inside repo_path).",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based inclusive start line.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive end line.",
                },
            },
            "required": ["repo_path", "file_path", "start_line", "end_line"],
        },
    },
    {
        "name": "local_rag_ask",
        "description": "Stage 1 (Jina search) + Stage 2 (Qwen3.5-4B on Ollama): Best for human Q&A; coding agents should prefer local_rag_search + local_rag_read_range for exact code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
                "query": {
                    "type": "string",
                    "description": "Question about the repository codebase.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of code chunks to retrieve (default: 5).",
                    "default": 5,
                },
            },
            "required": ["repo_path", "query"],
        },
    },
    {
        "name": "local_rag_map",
        "description": "Generate a compact PROJECT_MAP.md summarizing repository structure, entry points, and architecture using Qwen3.5-4B on Ollama.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
                "save_to_repo": {
                    "type": "boolean",
                    "description": "Whether to write PROJECT_MAP.md into the repository root.",
                    "default": True,
                },
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "local_rag_coverage",
        "description": "Measured (not estimated) index coverage: eligible vs fully indexed files, stale/missing/unreadable files, truncated chunks, and embedding backend health.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "local_rag_eval",
        "description": "Measured retrieval accuracy (Recall@1/3/k with 95% CI, MRR) against a labeled golden set. Returns status NO_EVAL_SET when none exists, in which case accuracy is NOT measured.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the repository.",
                },
                "eval_file": {
                    "type": "string",
                    "description": "Optional path to a golden set JSON (default lookup: <repo>/.local_rag_eval.json, then evals/<repo_name>.json).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Results considered per query (default: 5).",
                    "default": 5,
                },
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "local_rag_cache",
        "description": "List or clean local SQLite RAG index caches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "clean"],
                    "description": "Whether to list existing caches or clean/delete caches.",
                },
                "repo_path": {
                    "type": "string",
                    "description": "Target repository path when cleaning a single cache.",
                },
                "all": {
                    "type": "boolean",
                    "description": "Set true to delete all cached databases when action is 'clean'.",
                    "default": False,
                },
            },
            "required": ["action"],
        },
    },
]


def _require_arg(arguments: Dict[str, Any], key: str, tool_name: str) -> Any:
    val = arguments.get(key)
    if val is None or (isinstance(val, str) and not val.strip()):
        raise ValueError(f"Missing required argument '{key}' for {tool_name}.")
    return val


def handle_tool_call(name: str, arguments: Dict[str, Any]) -> str:
    if name == "local_rag_index":
        repo_path = str(_require_arg(arguments, "repo_path", name))
        force = bool(arguments.get("force", False))
        enable_vlm = bool(arguments.get("enable_vlm", False))
        allow_large_repo = bool(arguments.get("allow_large_repo", False))
        stats = index_repository(
            repo_path,
            force_reindex=force,
            enable_vlm=enable_vlm,
            vlm_budget_seconds=45.0,
            keep_embedder_warm=True,
            embed_budget_seconds=MCP_EMBED_BUDGET_SECONDS,
            max_files_guard=MCP_MAX_FILES_GUARD,
            allow_large_repo=allow_large_repo,
        )
        payload = dict(stats.__dict__)
        if not getattr(stats, "partial", False):
            payload["coverage"] = compute_coverage(repo_path)
        return json.dumps(payload, indent=2)

    if name == "local_rag_search":
        repo_path = str(_require_arg(arguments, "repo_path", name))
        query = str(_require_arg(arguments, "query", name))
        top_k = int(arguments.get("top_k", 5))
        modality = arguments.get("modality")
        path_prefix = arguments.get("path_prefix")
        auto_index = bool(arguments.get("auto_index", True))
        hits = search_repository(
            repo_path,
            query=query,
            top_k=top_k,
            modality=modality,
            path_prefix=path_prefix,
            auto_index=auto_index,
            enable_vlm=False,
            embed_budget_seconds=MCP_SEARCH_EMBED_BUDGET_SECONDS,
            max_files_guard=MCP_MAX_FILES_GUARD,
        )
        lines = []
        for idx, h in enumerate(hits, 1):
            sym_part = f" [{h.symbol}]" if h.symbol else ""
            mod_bits = []
            if h.modality != "code":
                mod_bits.append(h.modality)
            if h.page is not None:
                mod_bits.append(f"p.{h.page}")
            mod_part = f" [{' | '.join(mod_bits)}]" if mod_bits else ""
            lines.append(
                f"### #{idx} `{h.file_path}`{mod_part} (lines {h.start_line}-{h.end_line}{sym_part}, score={h.hybrid_score})\n"
                f"```\n{h.content}\n```"
            )
        return "\n\n".join(lines) if lines else "No matching chunks found."

    if name == "local_rag_ask":
        repo_path = str(_require_arg(arguments, "repo_path", name))
        query = str(_require_arg(arguments, "query", name))
        top_k = int(arguments.get("top_k", 5))
        hits = search_repository(
            repo_path,
            query=query,
            top_k=top_k,
            enable_vlm=False,
            embed_budget_seconds=MCP_SEARCH_EMBED_BUDGET_SECONDS,
            max_files_guard=MCP_MAX_FILES_GUARD,
        )
        summary = summarize_search_hits(query=query, hits=hits)
        refs = "\n".join(
            f"- `{h.file_path}:{h.start_line}-{h.end_line}` (score={h.hybrid_score})"
            for h in hits
        )
        return f"### Local RAG Summary\n\n{summary}\n\n### Retrieved References\n{refs}"

    if name == "local_rag_map":
        repo_path = str(_require_arg(arguments, "repo_path", name))
        save_to_repo = bool(arguments.get("save_to_repo", True))
        out_path = str(Path(repo_path).resolve() / "PROJECT_MAP.md") if save_to_repo else None
        return generate_project_map(repo_path=repo_path, output_path=out_path)

    if name == "local_rag_read_range":
        root = Path(str(_require_arg(arguments, "repo_path", name))).resolve()
        raw_fp = Path(str(_require_arg(arguments, "file_path", name)))
        target = (raw_fp if raw_fp.is_absolute() else (root / raw_fp)).resolve()
        try:
            rel = target.relative_to(root).as_posix()
        except ValueError:
            raise ValueError(f"Access denied: '{arguments['file_path']}' is outside repo_path.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel}")

        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        start = max(1, int(_require_arg(arguments, "start_line", name)))
        end = min(total, int(_require_arg(arguments, "end_line", name)))
        if start > end:
            return f"File `{rel}` has {total} lines (requested {start}-{end} is empty)."
        numbered = "\n".join(f"{ln}: {all_lines[ln - 1]}" for ln in range(start, end + 1))
        return f"### `{rel}` (lines {start}-{end} of {total})\n```\n{numbered}\n```"

    if name == "local_rag_coverage":
        return json.dumps(compute_coverage(str(_require_arg(arguments, "repo_path", name))), indent=2)

    if name == "local_rag_eval":
        res = evaluate_repository(
            str(_require_arg(arguments, "repo_path", name)),
            eval_file=arguments.get("eval_file"),
            top_k=int(arguments.get("top_k", 5)),
        )
        return json.dumps(res, indent=2)

    if name == "local_rag_cache":
        action = str(_require_arg(arguments, "action", name))
        if action == "list":
            return json.dumps(list_caches(), indent=2)
        if action == "clean":
            res = clean_caches(
                repo_path=arguments.get("repo_path"),
                clean_all=bool(arguments.get("all", False)),
            )
            return json.dumps(res, indent=2)
        raise ValueError(f"Unknown cache action: {action}")

    raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _start_background_warmup()
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOLS},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                text_out = handle_tool_call(tool_name, tool_args)
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": text_out}],
                        "isError": False,
                    },
                }
            except ValueError as err:
                log_event(
                    "mcp_error",
                    repo=str(tool_args.get("repo_path", "")),
                    stages_ms={},
                    meta={"tool": tool_name, "error": str(err)},
                )
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Invalid arguments for {tool_name}: {err}"}],
                        "isError": True,
                    },
                }
            except Exception as err:
                log_event(
                    "mcp_error",
                    repo=str(tool_args.get("repo_path", "")),
                    stages_ms={},
                    meta={"tool": tool_name, "error": str(err)},
                )
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"Error executing {tool_name}: {err}\n{traceback.format_exc()}",
                            }
                        ],
                        "isError": True,
                    },
                }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif msg_id is not None:
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
