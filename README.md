# Local Multimodal RAG - Hybrid Code & Multimodal Document Explorer

<p align="center">
  <a href="https://huggingface.co/spaces/Dioscuri222/local-multimodal-rag" target="_blank">
    <img src="https://img.shields.io/badge/TRY%20IT%20OUT-HUGGING%20FACE%20SPACE-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=1e2230" alt="Try It Out on Hugging Face Space" />
  </a>
  <a href="https://github.com/Dioscuri222/local-multimodal-rag" target="_blank">
    <img src="https://img.shields.io/badge/PROJECT-GITHUB%20REPO-38BDF8?style=for-the-badge&logo=github&logoColor=white&labelColor=1e2230" alt="GitHub Repo" />
  </a>
  <a href="#architecture-multimodal-2-stage-hybrid--4gb-vram-handoff">
    <img src="https://img.shields.io/badge/ENGINE-SQLITE%20FTS5%20%2B%20RRF-34D399?style=for-the-badge&logo=sqlite&logoColor=34D399&labelColor=1e2230" alt="SQLite FTS5 + RRF" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-6EE7B7?style=for-the-badge&logo=python&logoColor=white&labelColor=1e2230" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/ZEROGPU-GRADIO%205-FB7185?style=for-the-badge&logo=gradio&logoColor=white&labelColor=1e2230" alt="ZeroGPU Gradio 5" />
  <img src="https://img.shields.io/badge/MCP%20SERVER-READY-A78BFA?style=for-the-badge&logo=anthropic&logoColor=white&labelColor=1e2230" alt="MCP Server Ready" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/Dioscuri222/local-multimodal-rag" target="_blank">
    <img src="https://img.shields.io/badge/%F0%9F%9A%80%20LIVE%20DEMO-LAUNCH%20ZEROGPU%20SPACE-38BDF8?style=for-the-badge&labelColor=1e2230" alt="Launch ZeroGPU Space" />
  </a>
</p>

A **100% local codebase & multimodal document indexing tool** that maps repositories and retrieves relevant code, PDFs, Office documents, tables, LaTeX equations, and images without spending cloud AI tokens.

> **Portfolio Guideline**
> - *The Problem: AI coding assistants burn through cloud tokens and risk exposing private code/documents when scanning entire repositories from scratch, while heavy local LLMs and multimodal pipelines fail on entry-level laptops (4GB VRAM).*
> - *Real-World Scenario: Imagine onboarding onto an unfamiliar repo containing 200+ source files alongside PDF specs, Excel benchmarks, PowerPoint decks, and architecture diagrams on a 4GB VRAM laptop. Instead of feeding raw files into cloud APIs, `Local Multimodal RAG` indexes both code and multimodal documents into a single SQLite v3 + FTS5 database, uses hybrid search (Jina Code Embeddings + BM25 fused via RRF with `modality` and `page` metadata) to pinpoint exact functions, tables, equations, or pages, and hands only those snippets to the coding agent via MCP (`local_rag_search` + `local_rag_read_range`).*
> - *Key Engineering Highlights: AST/brace-aware code chunking, zip-bomb/pixel-bomb-guarded multimodal parsers (`PyMuPDF`, `python-docx`, `python-pptx`, `openpyxl`, `Pillow`), Markdown table & LaTeX `$$...$$` extraction, strict 4GB VRAM handoff across Ollama VLM (`qwen3-vl:4b`), Jina embedder, and `Qwen3.5-4B-GGUF:Q4_K_M`, SHA-256 + `git diff` incremental auto-sync, SQLite VLM image-hash cache + KV cache tuning, optional PyO3 Rust accelerator (`1.52x` faster scan / `~27%` faster cosine scoring), and deterministic coverage + golden-set evaluation.*

---

## Architecture (Multimodal 2-Stage Hybrid + 4GB VRAM Handoff)

![LocalRAG Multimodal Architecture](assets/architecture_multimodal.png)

1. **Stage 1 — Code + Multimodal Ingestion & Hybrid Search (`scanner.py`, `multimodal.py`, `indexer.py`)**
   - **Code & Text:** AST-aware Python chunking (`ClassName.method_name`), comment/string-aware brace block chunking for JS/TS/Go/Rust/C-family, non-truncating long-line splitting, plus Markdown table (`modality="table"`) and block LaTeX `$$...$$` (`modality="equation"`) extraction.
   - **Multimodal Documents:**
     - **PDF (`.pdf`):** Page-numbered text (`modality="doc"`), structured Markdown tables via `PyMuPDF` `find_tables()` (`modality="table"`), LaTeX blocks (`modality="equation"`), and embedded PDF image extraction (`xref`) enriched via VLM.
     - **Office (`.docx`, `.pptx`, `.xlsx`):** Paragraphs, slide-numbered text/tables, and sheet-numbered tables with row/column caps.
     - **Images (`.png`, `.jpg`, `.jpeg`, `.webp`) & Linked Markdown Images:** Captioned via local Ollama VLM (`qwen3-vl:4b` default, override via `LOCAL_RAG_VLM_MODEL` — supports `qwen3-vl:4b`, `gemma3:4b`, or `minicpm-v` with `think: false`, `768px` max resize, `num_ctx: 2048`, `512`-token cap, static system-prompt KV reuse, SQLite `vlm_cache` image-hash deduplication, and `vlm_budget_seconds` time cap: `60s` CLI / `45s` MCP opt-in) under strict 4GB VRAM handoff (`evict_ollama_vram()` + `unload_cached_embedder()` lazily on cache miss, `keep_alive: 0` eviction after batch) and safe metadata fallback when VLM is offline or budget is reached.
   - **Performance & Anti-Timeout Controls:** Prefers PyTorch CUDA FP16 (`torch.inference_mode()`) directly on GPU when cached locally (default `jinaai/jina-embeddings-v2-base-code`, optional override via `LOCAL_RAG_EMBED_MODEL`), keeps Stage 1 embedder warm across MCP `index` → `search` calls (`keep_embedder_warm=True`), defaults MCP `local_rag_index` / `local_rag_search` to `enable_vlm=False` to avoid client timeouts, skips portable runtimes (`python_embeded/`, `__pypackages__/`), and supports per-repo `.local_rag_ignore` files.
   - **Optional ONNX Embedder:** Select `--backend onnx` to use ONNX Runtime (FP16 with CUDA, dynamic INT8 with CPU); explicit `onnx-fp16` and `onnx-int8` variants are also available. ONNX graphs are exported from the locally cached Hugging Face model and stored under `~/.cache/local_rag/onnx` (override with `LOCAL_RAG_ONNX_CACHE`). If ONNX Runtime, export, or provider initialization is unavailable, the embedder falls back to PyTorch. The returned embedding remains 768-dimensional and L2-normalized.
   - **Structured Telemetry (`telemetry.py`):** Logs streaming `index_stage` checkpoints (`scan_done`, `vlm_progress`, `embed_start`) plus per-stage timings (`scan_ms`, `vlm_ms`, `embed_ms`, `db_ms`, `embed_query_ms`, `score_ms`), dominant bottlenecks, and fallbacks to `data/localrag.log.jsonl` (5 MB auto-rotation, optional syslog forwarding via `LOCAL_RAG_SYSLOG_ADDR=host:port`).
   - **Security Guards:** 25 MB binary size limit, zip-bomb & archive path-traversal validation for Office files, Pillow pixel-bomb limit, and repo-root containment for Markdown image paths.
   - **Storage & Sync:** Incremental SQLite **Schema v3** + FTS5 (`data/<repo_name>_<hash>.db`) storing `modality` (`code | doc | table | equation | image`) and `page` metadata, with SHA-256 change detection, git-fast incremental sync, and automatic sync on `search` (`auto_index=True`).
   - **Scoring:** Vectorized cosine similarity fused with SQLite FTS5 BM25 via Reciprocal Rank Fusion (RRF), lexical bonus, implementation-vs-docs tie-breaker (`Recall@1: 91.7%`, `Recall@3: 100.0%`, `MRR: 0.9583`), per-file diversification, and optional `modality` filtering.

2. **Stage 2 — Local Summarizer (`summarizer.py`)**
   - **Runtime:** Ollama (`http://127.0.0.1:11434`)
   - **Model:** `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` (override via `LOCAL_RAG_LLM_MODEL`, configured with `think: false`, `num_ctx: 4096`, `keep_alive: "2m"`, and context-budget guarding).
   - **Capabilities:**
     - Synthesize concise answers with exact file, line, modality, and page citations from Stage 1 search hits (`ask`), with distinct handling for offline vs timeout errors.
     - Generate a comprehensive `PROJECT_MAP.md` summarizing repository architecture and entry points (`map`).

---

## Quick Setup

```bash
git clone https://github.com/Dioscuri222/local-multimodal-rag.git
cd local-multimodal-rag
pip install -r requirements.txt

# Optional ONNX CPU or CUDA runtime (install only one runtime package)
pip install onnx onnxruntime
# For CUDA, use a compatible onnxruntime-gpu build instead of onnxruntime.

# Pull local embedding, summarizer, and optional VLM models in Ollama
ollama pull unclemusclez/jina-embeddings-v2-base-code
ollama pull hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M  # Local GGUF summarizer (override via LOCAL_RAG_LLM_MODEL)
ollama pull qwen3-vl:4b                          # Optional: local VLM for image captioning (override via LOCAL_RAG_VLM_MODEL)

# Recommended on 4GB VRAM GPUs (halves Ollama KV cache VRAM & prevents CPU spill):
# setx OLLAMA_FLASH_ATTENTION 1
# setx OLLAMA_KV_CACHE_TYPE q8_0
```

---

## CLI Usage

Run from `your-directory/LocalRAG`:

```bash
# 1. Check GPU, PyTorch CUDA, and Ollama model status
python cli.py status

# 2. Index a repository (incremental — caches vectors in data/; use --no-vlm for fastest text/table indexing)
python cli.py index "/path/to/your/repo"
python cli.py index "/path/to/your/repo" --no-vlm
python cli.py index "/path/to/your/repo" --backend onnx

# 3. Stage 1 Only: Fast semantic + hybrid search (optional --modality filter: code|doc|table|equation|image)
python cli.py search "where are vector embeddings stored in SQLite?" --repo "/path/to/your/repo" --top-k 5
python cli.py search "Q1 revenue breakdown" --repo "/path/to/your/repo" --modality table --top-k 3

# 4. Stage 1 + Stage 2: Search code and summarize the answer with Qwen3.5-4B
python cli.py ask "how does incremental indexing and lexical scoring work?" --repo "/path/to/your/repo"

# 5. Generate PROJECT_MAP.md for a repository
python cli.py map --repo "/path/to/your/repo"

# 6. Verify index completeness against the files on disk (measured, not estimated)
python cli.py coverage "/path/to/your/repo"

# 7. Measure real retrieval accuracy against a labeled golden set
python cli.py eval "/path/to/your/repo" --verbose
python cli.py eval "/path/to/your/repo" --backend onnx-int8

# 8. Manage cached index databases
python cli.py cache list
python cli.py cache clean --repo "/path/to/your/repo"

# 9. Inspect structured JSONL pipeline bottlenecks & fallbacks
python cli.py logs --limit 20
python cli.py logs --event index
```

---

## Measuring accuracy (no estimates)

Two different questions, two different measurements:

**1. Coverage — "was everything actually read?"** (`coverage`, also printed after `index`)
Deterministic. The repo is re-scanned from disk and compared against the index. A file counts as *fully indexed* only if its SHA-256 matches **and** the stored chunk count equals what the scanner produces now.
`coverage % = fully indexed files / eligible files` — eligible = supported files that are not ignored (including ones that could not be read: too large, binary, read error). The report also lists stale/missing/incomplete files, chunks whose text was truncated, extensions that were skipped as unsupported, and whether the embedding backend fell back to the degraded `lexical-hash` mode.

**2. Retrieval accuracy — "does search find the right code?"** (`eval`)
Needs ground truth, so it runs a labeled golden set and reports **Recall@1/3/k** (with a 95% Wilson interval, because small sets are noisy) and **MRR**. If no golden set exists, it says `NO_EVAL_SET` — accuracy is *not measured*, never guessed.

Golden set format (`<repo>/.local_rag_eval.json`, or `evals/<repo_name>.json` next to this tool):

```json
{
  "cases": [
    {"id": "jwt", "query": "where is the JWT verified", "expected": [{"file": "src/middleware/auth.js"}]},
    {"id": "db",  "query": "database connection pool", "expected": [{"file": "src/db.js", "lines": [1, 20]}]}
  ]
}
```

A hit is correct when a returned chunk is in an expected file (and overlaps `lines`, if given). Write labels from the source, not from search output, and keep a mix of easy and hard queries — a golden set of only lexically obvious queries will score 100% and tell you little. Results are valid for that golden set only. The `evals/` folder and `.local_rag_eval.json` are never indexed, so labels cannot leak into search.

---

## Optional MCP Server Integration for your AI Agent (`mcp_server.py`)

`mcp_server.py` exposes a standard JSON-RPC 2.0 stdio MCP server with 8 tools:
- `local_rag_index` (also returns measured `coverage`)
- `local_rag_search` *(preferred for coding agents)*
- `local_rag_read_range` *(read exact line ranges around search hits without loading whole files)*
- `local_rag_ask` *(best for human CLI/Q&A)*
- `local_rag_map`
- `local_rag_coverage`
- `local_rag_eval`
- `local_rag_cache`

Example MCP config entry:
```json
{
  "mcpServers": {
    "local-rag": {
      "command": "python",
      "args": ["/path/to/your-directory/LocalRAG/mcp_server.py"]
    }
  }
}
```

---

## Optional Rust Hybrid Accelerator (`rust_core/`)

`local_rag_core` is an optional `PyO3` + `rayon` + `sha2` extension ([PLAN_RUST_HYBRID.md](PLAN_RUST_HYBRID.md)) that accelerates parallel file reading/SHA-256 hashing (`read_and_hash_files`) and raw SQLite BLOB dot-product scoring (`cosine_scores`), with automatic pure-Python/NumPy fallback when not compiled.

- **Measured Benchmarks:**
  - `scan_repository` on `OpenAmika` (195 files, 4,849 chunks, best of 3 warm runs): **527.1 ms (Rust)** vs **799.7 ms (Python)** (**1.52x / +34.1% faster**, 100% hash & chunk parity).
  - `cosine_scores` on 5,000 × 768-d vectors: **9.2 ms (Rust)** vs **12.6 ms (NumPy)** (**~27% faster**, `max_diff = 1.27e-07`).

```powershell
# Optional build (requires Rust toolchain + MSVC C++ Build Tools + maturin)
python -m maturin build --release --manifest-path rust_core/Cargo.toml -i python
pip install --force-reinstall --no-deps rust_core/target/wheels/local_rag_core-*.whl
```

---

## Anti-Timeout Checkpointing & Optional Remote GPU Offload (Colab G4 96GB)

- **Skip-Before-Parse Non-Git Sync & Zero-Truncation Tables:** Unchanged PDF/Office/code files on non-git folders skip parsing via `(size, mtime)` + SHA-256 checks before invoking parsers; long Markdown/PDF/DOCX/PPTX tables split by row boundaries repeating headers on every chunk (`truncated=False`).
- **In-Memory Vector Matrix Cache & Scoped Hybrid Search:** Warm queries score against a bounded contiguous float32 matrix cache (auto-invalidated on DB/WAL writes) with `camelCase`/`snake_case` FTS5 expansion, symbol-match bonus, and optional MCP `path_prefix` + `auto_index` parameters.
- **Checkpointed Batch Indexing & Safety Guards:** MCP `local_rag_index` commits file-aligned batches (256 chunks per checkpoint) within a **45s budget** (`30s` during `local_rag_search` auto-index) and protects against accidental OS-root or >5,000-file scans unless `allow_large_repo=true`. Large repos save partial progress and resume cleanly on the next call.
- **MCP Background Warmup & Error Telemetry:** `mcp_server.py` warms the cached `onnx-fp16` CUDA session in the background on `initialize` (with cached `.opt.onnx` optimized graphs) and logs `mcp_error` events to `data/localrag.log.jsonl`.
- **Optional Remote GPU Offload (Google Colab G4 96GB / L4 / A100):** Supported via `remote_gpu.py` (`LOCAL_RAG_REMOTE_URL` + `LOCAL_RAG_REMOTE_TOKEN` or `--remote-url`). Bulk indexing (`>= 32` chunks) offloads over authenticated HTTPS while single-query search stays instant on local GPU—with automatic local fallback if the remote worker disconnects.
