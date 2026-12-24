import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import requests

try:
    import local_rag_core as _rust_core  # Optional PyO3 Rust accelerator
except ImportError:
    _rust_core = None

from remote_gpu import RemoteGPUClient, get_remote_config
from scanner import CodeChunk, RepoScanResult, scan_repository, scan_specific_files
from telemetry import log_event

_PDF_XREF_RE = re.compile(r"_xref_(\d+)$")
_MD_LINKED_IMG_RE = re.compile(r"^Linked Image:\s*(.+)$", re.MULTILINE)

SCHEMA_VERSION = "3"
DEFAULT_JINA_HF_MODEL = os.environ.get("LOCAL_RAG_EMBED_MODEL", "jinaai/jina-embeddings-v2-base-code")
DEFAULT_JINA_OLLAMA_MODEL = os.environ.get(
    "LOCAL_RAG_OLLAMA_EMBED_MODEL", "unclemusclez/jina-embeddings-v2-base-code"
)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
CACHE_ROOT = Path(__file__).resolve().parent / "data"


def get_http_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def evict_ollama_vram(
    ollama_url: str = OLLAMA_BASE_URL,
    session: Optional[requests.Session] = None,
    wait_seconds: float = 2.0,
) -> List[str]:
    """Unload any models currently held in Ollama VRAM so Stage 1 CUDA/VLM has full headroom."""
    sess = session or get_http_session()
    base = ollama_url.rstrip("/")
    evicted: List[str] = []
    try:
        resp = sess.get(f"{base}/api/ps", timeout=1.0)
        if resp.status_code != 200:
            return evicted
        models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        for name in models:
            try:
                sess.post(
                    f"{base}/api/generate",
                    json={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                    timeout=5,
                )
                evicted.append(name)
            except Exception:
                pass
        if evicted and wait_seconds > 0:
            deadline = time.perf_counter() + wait_seconds
            while time.perf_counter() < deadline:
                try:
                    check = sess.get(f"{base}/api/ps", timeout=2)
                    if check.status_code == 200 and not check.json().get("models"):
                        break
                except Exception:
                    break
                time.sleep(0.15)
    except Exception:
        pass
    return evicted


@dataclass
class SearchHit:
    file_path: str
    abs_path: str
    start_line: int
    end_line: int
    content: str
    semantic_score: float
    hybrid_score: float
    symbol: str = ""
    bm25_rank: Optional[int] = None
    modality: str = "code"
    page: Optional[int] = None


@dataclass
class IndexStats:
    repo_root: str
    db_path: str
    total_files: int
    indexed_files: int
    skipped_unchanged_files: int
    removed_files: int
    total_chunks: int
    new_chunks_embedded: int
    backend_used: str
    elapsed_seconds: float
    sync_mode: str = "full-sha256"
    partial: bool = False
    remaining_files: int = 0
    remaining_chunks: int = 0
    guard_triggered: Optional[str] = None


_PROTECTED_WINDOWS_DIRS: Set[str] = {
    "c:\\windows",
    "c:\\users",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata",
}


def _is_protected_os_root(root: Path) -> bool:
    """Return True for OS/drive roots that should never be indexed accidentally."""
    resolved = root.resolve()
    if resolved.parent == resolved:
        return True
    norm = str(resolved).lower().rstrip("\\/")
    return norm in _PROTECTED_WINDOWS_DIRS


def _resolve_writable_cache_dir() -> Path:
    candidates = [
        CACHE_ROOT,
        Path(tempfile.gettempdir()) / "local_rag_cache",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def get_repo_db_path(repo_path: str, custom_db_path: Optional[str] = None) -> Path:
    if custom_db_path:
        return Path(custom_db_path).resolve()
    root = Path(repo_path).resolve()
    short_hash = hashlib.sha256(str(root).lower().encode("utf-8")).hexdigest()[:10]
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", root.name) or "repo"
    cache_dir = _resolve_writable_cache_dir()
    return cache_dir / f"{safe_name}_{short_hash}.db"


class JinaCodeEmbedder:
    """
    Hybrid Jina Code Embedder supporting:
    1. PyTorch + Transformers (`jinaai/jina-embeddings-v2-base-code`) on CUDA FP16 / CPU
    2. ONNX Runtime with FP16 on CUDA or dynamic INT8 on CPU
    3. Ollama `/api/embed` (`unclemusclez/jina-embeddings-v2-base-code`)
    Automatically releases VRAM after encoding so Stage 2 LLM has maximum headroom on 4GB GPUs.
    """

    def __init__(
        self,
        backend: str = "auto",
        hf_model: str = DEFAULT_JINA_HF_MODEL,
        ollama_model: str = DEFAULT_JINA_OLLAMA_MODEL,
        ollama_url: str = OLLAMA_BASE_URL,
        device: Optional[str] = None,
    ):
        self.backend = backend  # auto, torch, onnx[-fp16|-int8], ollama, or hash
        self.hf_model = hf_model
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.device = device
        self._tokenizer = None
        self._model = None
        self._onnx_session = None
        self.active_backend: Optional[str] = None
        self._lock = threading.RLock()

    def _is_ollama_model_available(self) -> bool:
        try:
            resp = get_http_session().get(f"{self.ollama_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            target_base = self.ollama_model.split(":")[0].lower()
            return any(target_base in m.lower() for m in models)
        except Exception:
            return False

    def _init_torch(self) -> None:
        import torch
        import transformers.pytorch_utils as _pt_utils
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if not hasattr(_pt_utils, "find_pruneable_heads_and_indices"):
            def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
                mask = torch.ones(n_heads, head_size)
                heads = set(heads) - already_pruned_heads
                for head in heads:
                    head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                index = torch.arange(len(mask))[mask].long()
                return heads, index
            _pt_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices

        if not hasattr(_pt_utils, "prune_linear_layer"):
            def _prune_linear_layer(layer, index, dim=0):
                index = index.to(layer.weight.device)
                W = layer.weight.index_select(dim, index).clone().detach()
                if layer.bias is not None:
                    b = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
                new_size = list(layer.weight.size())
                new_size[dim] = len(index)
                new_layer = torch.nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
                new_layer.weight.requires_grad = False
                new_layer.weight.copy_(W.contiguous())
                new_layer.weight.requires_grad = True
                if layer.bias is not None:
                    new_layer.bias.requires_grad = False
                    new_layer.bias.copy_(b.contiguous())
                    new_layer.bias.requires_grad = True
                return new_layer
            _pt_utils.prune_linear_layer = _prune_linear_layer

        if not hasattr(_pt_utils, "apply_chunking_to_forward"):
            def _apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
                if chunk_size > 0:
                    num_chunks = input_tensors[0].shape[chunk_dim] // chunk_size
                    input_tensors_chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    output_chunks = tuple(forward_fn(*chunk) for chunk in zip(*input_tensors_chunks))
                    return torch.cat(output_chunks, dim=chunk_dim)
                return forward_fn(*input_tensors)
            _pt_utils.apply_chunking_to_forward = _apply_chunking_to_forward

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model, trust_remote_code=True, local_files_only=True
        )
        config = AutoConfig.from_pretrained(
            self.hf_model, trust_remote_code=True, local_files_only=True
        )
        if not hasattr(config, "is_decoder"):
            config.is_decoder = False
        if not hasattr(config, "add_cross_attention"):
            config.add_cross_attention = False
        try:
            self._model = AutoModel.from_pretrained(
                self.hf_model,
                config=config,
                trust_remote_code=True,
                dtype=dtype,
                local_files_only=True,
            )
        except TypeError:
            self._model = AutoModel.from_pretrained(
                self.hf_model,
                config=config,
                trust_remote_code=True,
                torch_dtype=dtype,
                local_files_only=True,
            )
        self._model.to(self.device)
        if not hasattr(self._model, "get_extended_attention_mask"):
            def _get_extended_attention_mask(attention_mask, input_shape, device=None):
                if attention_mask.dim() == 3:
                    extended = attention_mask[:, None, :, :]
                elif attention_mask.dim() == 2:
                    extended = attention_mask[:, None, None, :]
                else:
                    raise ValueError(f"Wrong shape for attention_mask ({attention_mask.shape})")
                extended = extended.to(dtype=dtype)
                return (1.0 - extended) * torch.finfo(dtype).min
            self._model.get_extended_attention_mask = _get_extended_attention_mask
        if not hasattr(self._model, "get_head_mask"):
            self._model.get_head_mask = lambda head_mask, num_hidden_layers: [None] * num_hidden_layers
        self._model.eval()
        self.active_backend = f"torch ({self.hf_model} on {self.device})"

    def _encode_lexical_hash(self, texts: List[str], dim: int = 768) -> np.ndarray:
        """Offline feature-hashing vector fallback when neither PyTorch model weights nor Ollama are offline/reachable."""
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-zA-Z0-9_.-]{2,}", text.lower())
            if not tokens:
                continue
            for tok in tokens:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % dim
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                vecs[row_idx, idx] += sign
            norm = float(np.linalg.norm(vecs[row_idx]))
            if norm > 0:
                vecs[row_idx] /= norm
        return vecs

    def _onnx_cache_paths(self, quantization: str) -> Tuple[Path, Path]:
        model_key = re.sub(r"[^a-zA-Z0-9_.-]", "_", self.hf_model)
        default_cache = Path.home() / ".cache" / "local_rag" / "onnx"
        cache_root = Path(os.environ.get("LOCAL_RAG_ONNX_CACHE", default_cache))
        model_dir = cache_root / model_key
        return model_dir / "model.onnx", model_dir / f"model-{quantization}.onnx"

    def _has_cached_onnx_fp16(self) -> bool:
        if self.device == "cpu":
            return False
        _, quantized_path = self._onnx_cache_paths("fp16")
        if not quantized_path.is_file():
            return False
        try:
            import onnxruntime as ort

            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False

    def _init_onnx(self) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        available = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available and self.device != "cpu"
        quantization = self.backend.removeprefix("onnx-") if self.backend.startswith("onnx-") else None
        if quantization is None:
            quantization = "fp16" if cuda_available else "int8"
        if quantization not in {"fp16", "int8"}:
            raise ValueError(f"Unsupported ONNX quantization: {quantization}")
        if quantization == "fp16" and not cuda_available:
            raise RuntimeError("ONNX FP16 requires CUDAExecutionProvider; use backend='onnx-int8' on CPU")

        if quantization == "fp16":
            evict_ollama_vram(self.ollama_url)

        fp32_path, quantized_path = self._onnx_cache_paths(quantization)
        quantized_path.parent.mkdir(parents=True, exist_ok=True)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model, trust_remote_code=True, local_files_only=True
        )
        if not quantized_path.is_file():
            if not fp32_path.is_file():
                import torch

                original_device = self.device
                self.device = "cpu"
                try:
                    self._init_torch()
                    self._export_onnx(fp32_path, torch)
                finally:
                    self._model = None
                    self.active_backend = None
                    self.device = original_device
            if quantization == "fp16":
                import onnx
                from onnxruntime.transformers.float16 import convert_float_to_float16

                fp16_model = convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
                onnx.save(fp16_model, str(quantized_path))
            else:
                from onnxruntime.quantization import QuantType, quantize_dynamic

                quantize_dynamic(
                    str(fp32_path),
                    str(quantized_path),
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )

        sess_options = ort.SessionOptions()
        sess_options.inter_op_num_threads = 1
        sess_options.intra_op_num_threads = min(6, os.cpu_count() or 4)

        if quantization == "fp16":
            providers = [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        opt_path = quantized_path.with_suffix(".opt.onnx")
        if opt_path.is_file():
            try:
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                self._onnx_session = ort.InferenceSession(
                    str(opt_path), sess_options=sess_options, providers=providers
                )
            except Exception:
                opt_path.unlink(missing_ok=True)
                self._onnx_session = None

        if self._onnx_session is None:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.inter_op_num_threads = 1
            sess_options.intra_op_num_threads = min(6, os.cpu_count() or 4)
            try:
                sess_options.optimized_model_filepath = str(opt_path)
            except Exception:
                pass
            self._onnx_session = ort.InferenceSession(
                str(quantized_path), sess_options=sess_options, providers=providers
            )
        provider = self._onnx_session.get_providers()[0]
        self.active_backend = f"onnx-{quantization} ({self.hf_model}; {provider})"

    def _export_onnx(self, path: Path, torch) -> None:
        class EmbeddingModel(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, input_ids, attention_mask, token_type_ids):
                return self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )[0]

        self._model.eval()
        sample = self._tokenizer(
            ["onnx export"], padding=True, truncation=True, max_length=16, return_tensors="pt"
        )
        input_ids = sample["input_ids"].to(self.device)
        attention_mask = sample["attention_mask"].to(self.device)
        token_type_ids = sample.get("token_type_ids", torch.zeros_like(input_ids)).to(self.device)
        torch.onnx.export(
            EmbeddingModel(self._model),
            (input_ids, attention_mask, token_type_ids),
            str(path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "token_type_ids": {0: "batch", 1: "sequence"},
                "last_hidden_state": {0: "batch", 1: "sequence"},
            },
            opset_version=17,
            dynamo=False,
        )

    def _encode_onnx(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        input_names = {item.name for item in self._onnx_session.get_inputs()}
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self._tokenizer(
                batch, padding=True, truncation=True, max_length=1024, return_tensors="np"
            )
            input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
            attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
            feed = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in input_names:
                token_type_ids = encoded.get("token_type_ids", np.zeros_like(input_ids))
                feed["token_type_ids"] = np.asarray(token_type_ids, dtype=np.int64)

            token_embeddings = np.asarray(self._onnx_session.run(None, feed)[0], dtype=np.float32)
            if (
                token_embeddings.ndim != 3
                or token_embeddings.shape[:2] != attention_mask.shape
                or token_embeddings.shape[2] != 768
            ):
                raise ValueError(
                    f"ONNX model returned shape {token_embeddings.shape}; expected [batch, sequence, 768]"
                )
            mask = attention_mask[..., None].astype(np.float32)
            pooled = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.maximum(norms, 1e-12)
            all_vecs.append(normalized.astype(np.float32))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def _ensure_ready(self) -> None:
        with self._lock:
            self._ensure_ready_unlocked()

    def _ensure_ready_unlocked(self) -> None:
        if self.active_backend is not None and not self.active_backend.startswith("remote-gpu"):
            return

        if self.backend in {"hash", "lexical-hash"}:
            self.active_backend = "lexical-hash (offline fallback)"
            return

        if self.backend == "ollama":
            self.active_backend = f"ollama ({self.ollama_model})"
            return

        if self.backend == "torch":
            evict_ollama_vram(self.ollama_url)
            self._init_torch()
            return

        if self.backend == "onnx" or self.backend in {"onnx-fp16", "onnx-int8"}:
            try:
                self._init_onnx()
            except Exception as exc:
                self._onnx_session = None
                self._tokenizer = None
                self._model = None
                self._init_torch()
                self.active_backend = f"{self.active_backend} (ONNX fallback: {exc})"
            return

        # In auto mode, prefer cached ONNX FP16 on CUDA (avoids PyTorch import overhead)
        if self._has_cached_onnx_fp16():
            try:
                self._init_onnx()
                return
            except Exception:
                self._onnx_session = None
                self._tokenizer = None
                self.active_backend = None

        # Next, prefer PyTorch CUDA FP16 directly on GPU if cached locally
        try:
            import torch

            if torch.cuda.is_available():
                evict_ollama_vram(self.ollama_url)
                self._init_torch()
                return
        except Exception:
            pass

        if self._is_ollama_model_available():
            self.active_backend = f"ollama ({self.ollama_model})"
            return

        try:
            self._init_torch()
        except Exception:
            self.active_backend = "lexical-hash (offline fallback)"

    def _encode_torch(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        all_vecs: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                ).to(self.device)
                if "token_type_ids" not in encoded:
                    encoded["token_type_ids"] = torch.zeros_like(encoded["input_ids"])

                outputs = self._model(**encoded)
                token_embeddings = outputs[0]
                attention_mask = encoded["attention_mask"]
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                sum_embeddings = torch.sum(token_embeddings.float() * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                normalized = F.normalize(pooled, p=2, dim=1)
                all_vecs.append(normalized.cpu().numpy().astype(np.float32))

        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def _encode_ollama(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        session = get_http_session()
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = session.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.ollama_model, "input": batch, "keep_alive": "5s"},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            vecs = np.array(data["embeddings"], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vecs = vecs / norms
            all_vecs.append(vecs)
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        # Optional hybrid offload to remote GPU (e.g. Colab G4 96GB) for bulk indexing
        if self.backend in {"auto", "remote"}:
            try:
                remote_cfg = get_remote_config()
            except ValueError:
                remote_cfg = None
            if remote_cfg is not None and (
                self.backend == "remote" or len(texts) >= remote_cfg.min_chunks
            ):
                try:
                    client = RemoteGPUClient(remote_cfg)
                    vecs = client.embed(texts)
                    self.active_backend = f"remote-gpu ({remote_cfg.base_url})"
                    return vecs
                except Exception:
                    if self.backend == "remote":
                        self.backend = "auto"

        with self._lock:
            self._ensure_ready_unlocked()
            assert self.active_backend is not None
            if self.active_backend.startswith("ollama"):
                return self._encode_ollama(texts, batch_size=max(batch_size, 32))
            if self.active_backend.startswith("lexical-hash"):
                return self._encode_lexical_hash(texts)
            if self.active_backend.startswith("onnx-"):
                return self._encode_onnx(texts, batch_size=batch_size)
            return self._encode_torch(texts, batch_size=batch_size)

    def unload(self) -> None:
        self._onnx_session = None
        if self._tokenizer is not None:
            self._tokenizer = None
            self.active_backend = None
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self.active_backend = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


_EMBEDDER_CACHE: Dict[str, JinaCodeEmbedder] = {}

# Bounded in-memory vector matrix cache: db_path_str -> (stamp, meta_rows, matrix_f32)
_VECTOR_CACHE: Dict[str, Tuple[Tuple[str, int, int], List[Tuple[Any, ...]], np.ndarray]] = {}
_VECTOR_CACHE_LOCK = threading.Lock()
_VECTOR_CACHE_MAX_REPOS = 2
_VECTOR_CACHE_MAX_BYTES = 50 * 1024 * 1024


def _db_cache_stamp(conn: sqlite3.Connection) -> Tuple[str, int, int]:
    row = conn.execute("SELECT value FROM meta WHERE key='last_indexed';").fetchone()
    last_indexed = row[0] if row and row[0] else ""
    cnt, max_id = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks;").fetchone()
    return (last_indexed, int(cnt), int(max_id))


def _invalidate_vector_cache(db_path: Optional[Path] = None) -> None:
    with _VECTOR_CACHE_LOCK:
        if db_path is None:
            _VECTOR_CACHE.clear()
        else:
            _VECTOR_CACHE.pop(str(db_path.resolve()), None)


def _load_cached_vectors(
    db_path: Path,
    conn: sqlite3.Connection,
) -> Tuple[List[Tuple[Any, ...]], np.ndarray, bool]:
    """Return (meta_rows, contiguous_matrix_f32, cache_hit) for a repo SQLite DB."""
    key = str(db_path.resolve())
    try:
        stamp = _db_cache_stamp(conn)
    except sqlite3.Error:
        stamp = ("", 0, 0)

    with _VECTOR_CACHE_LOCK:
        entry = _VECTOR_CACHE.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1], entry[2], True

    raw_rows = conn.execute(
        "SELECT id, file_path, abs_path, start_line, end_line, symbol, content, embedding, modality, page FROM chunks;"
    ).fetchall()
    if not raw_rows:
        return [], np.zeros((0, 768), dtype=np.float32), False

    meta_rows: List[Tuple[Any, ...]] = []
    vec_list: List[np.ndarray] = []
    expected_dim: Optional[int] = None
    for row in raw_rows:
        arr = np.frombuffer(row[7], dtype=np.float32)
        if arr.size == 0:
            continue
        if expected_dim is None:
            expected_dim = arr.shape[0]
        if arr.shape[0] != expected_dim:
            continue
        meta_rows.append(
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[8], row[9])
        )
        vec_list.append(arr)

    if not vec_list:
        return [], np.zeros((0, 768), dtype=np.float32), False

    matrix = np.ascontiguousarray(np.vstack(vec_list), dtype=np.float32)
    if matrix.nbytes <= _VECTOR_CACHE_MAX_BYTES:
        with _VECTOR_CACHE_LOCK:
            if len(_VECTOR_CACHE) >= _VECTOR_CACHE_MAX_REPOS and key not in _VECTOR_CACHE:
                oldest_key = next(iter(_VECTOR_CACHE))
                _VECTOR_CACHE.pop(oldest_key, None)
            _VECTOR_CACHE[key] = (stamp, meta_rows, matrix)

    return meta_rows, matrix, False


def _get_cached_embedder(backend: str = "auto") -> JinaCodeEmbedder:
    if backend not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[backend] = JinaCodeEmbedder(backend=backend)
    return _EMBEDDER_CACHE[backend]


def unload_cached_embedder() -> None:
    for emb in _EMBEDDER_CACHE.values():
        emb.unload()
    _EMBEDDER_CACHE.clear()
    _invalidate_vector_cache()


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    conn.execute("PRAGMA cache_size=-16000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            file_path TEXT PRIMARY KEY,
            abs_path TEXT NOT NULL,
            ext TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            line_count INTEGER NOT NULL,
            file_hash TEXT NOT NULL,
            is_entry_point INTEGER NOT NULL,
            updated_at REAL NOT NULL,
            file_mtime REAL
        );
        """
    )
    # Non-destructive column backfill for existing v3 databases
    file_cols = {r[1] for r in conn.execute("PRAGMA table_info(files);").fetchall()}
    if "file_mtime" not in file_cols:
        conn.execute("ALTER TABLE files ADD COLUMN file_mtime REAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL,
            abs_path TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            symbol TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            embedding BLOB NOT NULL,
            modality TEXT NOT NULL DEFAULT 'code',
            page INTEGER
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality);")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS vlm_cache (
            cache_key TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            caption TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            file_path,
            symbol,
            content,
            tokenize="unicode61 tokenchars '_.'"
        );
        """
    )
    conn.commit()


def _needs_schema_migration(conn: sqlite3.Connection) -> bool:
    try:
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta';"
        ).fetchone()
        if not meta_exists:
            return True
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version';").fetchone()
        if not row or row[0] != SCHEMA_VERSION:
            return True
        fts_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts';"
        ).fetchone()
        if not fts_exists:
            return True
        cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks);").fetchall()}
        if not {"symbol", "modality", "page"}.issubset(cols):
            return True
        return False
    except sqlite3.Error:
        return True


def _reset_schema_for_migration(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks_fts;")
    conn.execute("DROP TABLE IF EXISTS chunks;")
    conn.execute("DROP TABLE IF EXISTS files;")
    conn.commit()
    init_db(conn)


def format_chunk_for_embedding(chunk: CodeChunk) -> str:
    loc = f"page {chunk.page}" if chunk.page is not None else f"lines {chunk.start_line}-{chunk.end_line}"
    tag = f"[{chunk.modality}] " if chunk.modality != "code" else ""
    if chunk.symbol:
        return f"{tag}File: {chunk.file_path} | Symbol: {chunk.symbol} ({loc})\n{chunk.content}"
    return f"{tag}File: {chunk.file_path} ({loc})\n{chunk.content}"


def _get_git_head(repo_root: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _try_git_changed_paths(
    repo_root: Path, last_git_head: Optional[str]
) -> Optional[Tuple[List[str], List[str], str]]:
    """
    Returns (existing_changed_rel_paths, deleted_rel_paths, current_head) if git fast-path
    can be used safely, otherwise None (triggering full SHA-256 scan).
    """
    if not last_git_head:
        return None
    current_head = _get_git_head(repo_root)
    if not current_head:
        return None

    changed: Set[str] = set()
    try:
        status_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if status_proc.returncode != 0:
            return None
        for line in status_proc.stdout.splitlines():
            if len(line) < 4:
                continue
            path_part = line[3:].strip()
            if " -> " in path_part:
                old_p, new_p = path_part.split(" -> ", 1)
                changed.add(old_p.strip().strip('"'))
                changed.add(new_p.strip().strip('"'))
            else:
                changed.add(path_part.strip('"'))

        if current_head != last_git_head:
            diff_proc = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--name-only", last_git_head, current_head],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if diff_proc.returncode != 0:
                return None
            for line in diff_proc.stdout.splitlines():
                p = line.strip().strip('"')
                if p:
                    changed.add(p)
    except Exception:
        return None

    # Normalize POSIX slashes and check for .gitignore / .local_rag_ignore changes
    normalized = {p.replace("\\", "/") for p in changed if p}
    if ".gitignore" in normalized or ".local_rag_ignore" in normalized:
        return None

    existing_changed: List[str] = []
    deleted: List[str] = []
    for rel in sorted(normalized):
        if (repo_root / rel).is_file():
            existing_changed.append(rel)
        else:
            deleted.append(rel)

    return existing_changed, deleted, current_head


def _delete_paths_from_db(conn: sqlite3.Connection, paths: List[str]) -> None:
    if not paths:
        return
    conn.executemany("DELETE FROM chunks_fts WHERE file_path = ?;", [(p,) for p in paths])
    conn.executemany("DELETE FROM chunks WHERE file_path = ?;", [(p,) for p in paths])
    conn.executemany("DELETE FROM files WHERE file_path = ?;", [(p,) for p in paths])


def _insert_chunks_and_fts(
    conn: sqlite3.Connection,
    chunks: List[CodeChunk],
    vectors: np.ndarray,
) -> None:
    for idx, c in enumerate(chunks):
        cur = conn.execute(
            """
            INSERT INTO chunks
            (file_path, abs_path, start_line, end_line, symbol, content, file_hash, embedding, modality, page)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                c.file_path,
                c.abs_path,
                c.start_line,
                c.end_line,
                c.symbol,
                c.content,
                c.file_hash,
                vectors[idx].tobytes(),
                c.modality,
                c.page,
            ),
        )
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, file_path, symbol, content) VALUES (?, ?, ?, ?);",
            (cur.lastrowid, c.file_path, c.symbol, c.content),
        )


def index_repository(
    repo_path: str,
    backend: str = "auto",
    force_reindex: bool = False,
    custom_db_path: Optional[str] = None,
    batch_size: int = 16,
    enable_vlm: bool = True,
    vlm_budget_seconds: Optional[float] = 60.0,
    keep_embedder_warm: bool = False,
    embed_budget_seconds: Optional[float] = None,
    checkpoint_chunk_batch: int = 256,
    max_files_guard: Optional[int] = None,
    allow_large_repo: bool = False,
) -> IndexStats:
    t0 = time.perf_counter()
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {root}")

    db_path = get_repo_db_path(str(root), custom_db_path)
    if not allow_large_repo and _is_protected_os_root(root):
        msg = (
            f"Refusing to index protected OS/drive root '{root}'. "
            "Target a specific project folder or pass allow_large_repo=True."
        )
        log_event("index_guard", repo=str(root), stages_ms={}, meta={"reason": "protected_os_root"})
        return IndexStats(
            repo_root=str(root),
            db_path=str(db_path),
            total_files=0,
            indexed_files=0,
            skipped_unchanged_files=0,
            removed_files=0,
            total_chunks=0,
            new_chunks_embedded=0,
            backend_used="guarded (skipped)",
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            sync_mode="guarded",
            partial=True,
            guard_triggered=msg,
        )

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    embedder = _get_cached_embedder(backend) if keep_embedder_warm else JinaCodeEmbedder(backend=backend)
    sync_mode = "full-sha256"

    try:
        needs_mig = _needs_schema_migration(conn)
        if needs_mig:
            _reset_schema_for_migration(conn)
            force_reindex = True
        else:
            init_db(conn)

        last_git_head_row = conn.execute(
            "SELECT value FROM meta WHERE key='last_git_head';"
        ).fetchone()
        last_git_head = last_git_head_row[0] if last_git_head_row else None

        if force_reindex:
            conn.execute("DELETE FROM chunks_fts;")
            conn.execute("DELETE FROM chunks;")
            conn.execute("DELETE FROM files;")
            conn.commit()

        existing_rows = conn.execute(
            "SELECT file_path, file_hash, size_bytes, file_mtime FROM files;"
        ).fetchall()
        existing_hashes: Dict[str, str] = {r[0]: r[1] for r in existing_rows}
        existing_stats: Dict[str, Tuple[int, Optional[float]]] = {
            r[0]: (int(r[2]), float(r[3]) if r[3] is not None else None) for r in existing_rows
        }

        git_fast = None if (force_reindex or not existing_hashes) else _try_git_changed_paths(root, last_git_head)

        t_scan0 = time.perf_counter()
        if git_fast is not None:
            sync_mode = "git-fast"
            existing_changed_rels, deleted_rels, current_head = git_fast
            removed_paths = set(deleted_rels) & set(existing_hashes.keys())
            if removed_paths:
                _delete_paths_from_db(conn, list(removed_paths))
                conn.commit()

            scan_result: RepoScanResult = (
                scan_specific_files(str(root), existing_changed_rels)
                if existing_changed_rels
                else RepoScanResult(repo_root=str(root))
            )
            changed_files = [
                f
                for f in scan_result.files
                if existing_hashes.get(f.rel_path) != f.file_hash
            ]
            changed_paths = {f.rel_path for f in changed_files}
            chunks_to_embed = [c for c in scan_result.chunks if c.file_path in changed_paths]
        else:
            scan_result = scan_repository(
                str(root),
                existing_hashes=existing_hashes if existing_hashes else None,
                existing_stats=existing_stats if existing_stats else None,
            )
            current_paths = {f.rel_path for f in scan_result.files}
            removed_paths = set(existing_hashes.keys()) - current_paths
            if removed_paths:
                _delete_paths_from_db(conn, list(removed_paths))
                conn.commit()

            changed_files = [
                f
                for f in scan_result.files
                if existing_hashes.get(f.rel_path) != f.file_hash
            ]
            # Backfill file_mtime for unchanged files whose hash matched (enables zero-read stat skip next call)
            mtime_updates = [
                (f.mtime, f.rel_path)
                for f in scan_result.files
                if f.mtime
                and existing_hashes.get(f.rel_path) == f.file_hash
                and (
                    existing_stats.get(f.rel_path) is None
                    or existing_stats[f.rel_path][1] is None
                    or abs(existing_stats[f.rel_path][1] - f.mtime) >= 1e-3
                )
            ]
            if mtime_updates:
                conn.executemany("UPDATE files SET file_mtime = ? WHERE file_path = ?;", mtime_updates)
                conn.commit()

            changed_paths = {f.rel_path for f in changed_files}
            chunks_to_embed = [c for c in scan_result.chunks if c.file_path in changed_paths]
            current_head = _get_git_head(root)
        scan_ms = (time.perf_counter() - t_scan0) * 1000.0

        vlm_ms = 0.0
        embed_ms = 0.0
        db_ms = 0.0
        fallbacks: List[str] = []
        vlm_captioned = 0
        partial = False
        guard_triggered: Optional[str] = None
        embedded_files_count = 0
        embedded_chunks_count = 0

        backend_used = "cached (no changes)"
        if (
            max_files_guard is not None
            and not allow_large_repo
            and len(changed_files) > max_files_guard
        ):
            guard_triggered = (
                f"Repository has {len(changed_files)} changed files ({len(chunks_to_embed)} chunks), "
                f"exceeding guard limit {max_files_guard}. Target a specific subfolder or pass allow_large_repo=True."
            )
            partial = True
            backend_used = "guarded (skipped)"
            fallbacks.append("max_files_guard")
            log_event(
                "index_guard",
                repo=str(root),
                stages_ms={"scan_ms": scan_ms},
                meta={
                    "reason": "max_files_guard",
                    "changed_files": len(changed_files),
                    "new_chunks": len(chunks_to_embed),
                    "limit": max_files_guard,
                },
            )
        elif chunks_to_embed:
            img_chunks_all = [c for c in chunks_to_embed if c.modality == "image"]
            log_event(
                "index_stage",
                repo=str(root),
                stages_ms={"scan_ms": scan_ms},
                meta={
                    "stage": "scan_done",
                    "changed_files": len(changed_files),
                    "new_chunks": len(chunks_to_embed),
                    "image_chunks": len(img_chunks_all),
                },
            )
            if enable_vlm and img_chunks_all:
                img_chunks = img_chunks_all
                from multimodal import caption_images_batch, resolve_safe_repo_path

                vlm_items: List[Dict[str, Any]] = []
                for c in img_chunks:
                    fp_low = c.file_path.lower()
                    xref_m = _PDF_XREF_RE.search(c.symbol or "")
                    if fp_low.endswith(".pdf") and xref_m:
                        vlm_items.append(
                            {
                                "pdf_path": Path(c.abs_path),
                                "xref": int(xref_m.group(1)),
                                "context": c.content,
                            }
                        )
                    elif fp_low.endswith((".md", ".mdx")):
                        lm = _MD_LINKED_IMG_RE.search(c.content)
                        resolved = (
                            resolve_safe_repo_path(root, Path(c.abs_path), lm.group(1).strip())
                            if lm
                            else None
                        )
                        vlm_items.append({"image_source": resolved, "context": c.content})
                    else:
                        vlm_items.append({"image_source": Path(c.abs_path), "context": c.content})

                def _log_vlm_progress(done: int, total: int, elapsed_ms: float) -> None:
                    if done % 5 == 0 or done == total:
                        log_event(
                            "index_stage",
                            repo=str(root),
                            stages_ms={"vlm_ms": elapsed_ms},
                            meta={"stage": "vlm_progress", "done": done, "total": total},
                        )

                t_vlm0 = time.perf_counter()
                evict_ollama_vram()
                captions = caption_images_batch(
                    vlm_items,
                    unload_embedder_fn=unload_cached_embedder,
                    budget_seconds=vlm_budget_seconds,
                    on_progress=_log_vlm_progress,
                    cache_conn=conn,
                )
                vlm_ms = (time.perf_counter() - t_vlm0) * 1000.0
                for c, cap in zip(img_chunks, captions):
                    if cap:
                        vlm_captioned += 1
                        c.content = f"{c.content}\nVisual Description: {cap}"
                        c.end_line = max(1, len(c.content.splitlines()))
                if vlm_captioned < len(img_chunks):
                    fallbacks.append("vlm_partial_or_offline")

            log_event(
                "index_stage",
                repo=str(root),
                stages_ms={"vlm_ms": vlm_ms},
                meta={"stage": "embed_start", "new_chunks": len(chunks_to_embed)},
            )

            # Group changed files and their chunks into file-aligned checkpoint batches
            chunks_by_file: Dict[str, List[CodeChunk]] = {}
            for c in chunks_to_embed:
                chunks_by_file.setdefault(c.file_path, []).append(c)

            file_batches: List[Tuple[List[Any], List[CodeChunk]]] = []
            cur_files: List[Any] = []
            cur_chunks: List[CodeChunk] = []
            max_batch_chunks = max(1, int(checkpoint_chunk_batch))
            for f in changed_files:
                f_chunks = chunks_by_file.get(f.rel_path, [])
                if cur_files and len(cur_chunks) + len(f_chunks) > max_batch_chunks:
                    file_batches.append((cur_files, cur_chunks))
                    cur_files = []
                    cur_chunks = []
                cur_files.append(f)
                cur_chunks.extend(f_chunks)
            if cur_files:
                file_batches.append((cur_files, cur_chunks))

            t_emb_loop0 = time.perf_counter()
            for batch_files, batch_chunks in file_batches:
                if (
                    embedded_chunks_count > 0
                    and embed_budget_seconds is not None
                    and (time.perf_counter() - t_emb_loop0) >= embed_budget_seconds
                ):
                    partial = True
                    fallbacks.append("embed_budget_exceeded")
                    break

                t_emb0 = time.perf_counter()
                texts = [format_chunk_for_embedding(c) for c in batch_chunks]
                vectors = embedder.encode(texts, batch_size=batch_size) if texts else np.zeros((0, 768), dtype=np.float32)
                embed_ms += (time.perf_counter() - t_emb0) * 1000.0
                backend_used = embedder.active_backend or backend

                t_db0 = time.perf_counter()
                batch_paths = [f.rel_path for f in batch_files]
                conn.executemany(
                    "DELETE FROM chunks_fts WHERE file_path = ?;",
                    [(p,) for p in batch_paths],
                )
                conn.executemany(
                    "DELETE FROM chunks WHERE file_path = ?;",
                    [(p,) for p in batch_paths],
                )
                now = time.time()
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO files
                    (file_path, abs_path, ext, size_bytes, line_count, file_hash, is_entry_point, updated_at, file_mtime)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            f.rel_path,
                            f.abs_path,
                            f.ext,
                            f.size_bytes,
                            f.line_count,
                            f.file_hash,
                            1 if f.is_entry_point else 0,
                            now,
                            f.mtime or None,
                        )
                        for f in batch_files
                    ],
                )
                _insert_chunks_and_fts(conn, batch_chunks, vectors)
                conn.commit()
                db_ms += (time.perf_counter() - t_db0) * 1000.0

                embedded_files_count += len(batch_files)
                embedded_chunks_count += len(batch_chunks)

            if backend_used.startswith("lexical-hash"):
                fallbacks.append("degraded_hash_backend")

        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('repo_root', ?);",
            (str(root),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?);",
            (SCHEMA_VERSION,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_indexed', ?);",
            (str(time.time()),),
        )
        if current_head and not partial:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_git_head', ?);",
                (current_head,),
            )
        if backend_used not in {"cached (no changes)", "guarded (skipped)"}:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('backend', ?);",
                (backend_used,),
            )
        conn.commit()

        total_files_in_db = conn.execute("SELECT COUNT(*) FROM files;").fetchone()[0]
        total_chunks_in_db = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
    finally:
        conn.close()
        if embedded_chunks_count > 0 or removed_paths or force_reindex:
            _invalidate_vector_cache(db_path)
        if not keep_embedder_warm:
            embedder.unload()

    remaining_files = max(0, len(changed_files) - embedded_files_count)
    remaining_chunks = max(0, len(chunks_to_embed) - embedded_chunks_count)
    unchanged_count = max(0, total_files_in_db - embedded_files_count)
    elapsed = round(time.perf_counter() - t0, 2)
    log_event(
        "index",
        repo=str(root),
        stages_ms={"scan_ms": scan_ms, "vlm_ms": vlm_ms, "embed_ms": embed_ms, "db_ms": db_ms},
        meta={
            "backend": backend_used,
            "sync_mode": sync_mode,
            "indexed_files": embedded_files_count,
            "new_chunks": embedded_chunks_count,
            "vlm_captioned": vlm_captioned,
            "partial": partial,
            "remaining_files": remaining_files,
            "remaining_chunks": remaining_chunks,
            "fallbacks": fallbacks,
        },
    )
    return IndexStats(
        repo_root=str(root),
        db_path=str(db_path),
        total_files=total_files_in_db,
        indexed_files=embedded_files_count,
        skipped_unchanged_files=unchanged_count,
        removed_files=len(removed_paths),
        total_chunks=total_chunks_in_db,
        new_chunks_embedded=embedded_chunks_count,
        backend_used=backend_used,
        elapsed_seconds=elapsed,
        sync_mode=sync_mode,
        partial=partial,
        remaining_files=remaining_files,
        remaining_chunks=remaining_chunks,
        guard_triggered=guard_triggered,
    )


_QUERY_STOPWORDS: Set[str] = {
    "where", "what", "when", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "or", "not", "for", "with", "from", "this", "that", "these", "those",
    "into", "onto", "upon", "about", "after", "before", "between", "under", "over",
    "are", "was", "were", "been", "being", "have", "has", "had", "does", "did", "can", "could",
    "will", "would", "should", "may", "might", "file", "files", "code", "handled", "used", "using",
}


_DOC_QUERY_HINTS = {"readme", "docs", "documentation", "markdown", "plan", "changelog"}
_TEST_QUERY_HINTS = {"test", "tests", "unittest", "pytest", "spec", "fixture", "mock"}


def _source_priority_adjustment(query: str, file_path: str, modality: str = "code") -> float:
    """Subtle tie-breaker favoring implementation code over README/tests on general code queries."""
    if modality != "code":
        return 0.0
    q_tokens = set(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
    fp_low = file_path.lower().replace("\\", "/")
    fname = Path(fp_low).name

    is_test_file = (
        fp_low.startswith("tests/")
        or "/tests/" in fp_low
        or fname.startswith("test_")
        or fname.endswith(("_test.py", ".test.ts", ".test.js", ".spec.ts", ".spec.js"))
    )
    if is_test_file and not (q_tokens & _TEST_QUERY_HINTS):
        return -0.04

    is_meta_doc = fname in {"readme.md", "project_map.md", "changelog.md"} or fname.startswith("plan_")
    if is_meta_doc and not (q_tokens & _DOC_QUERY_HINTS):
        return -0.035

    return 0.0


def compute_lexical_bonus(query: str, file_path: str, content: str) -> float:
    tokens = [
        t.lower()
        for t in re.findall(r"[a-zA-Z0-9_]{3,}", query)
        if t.lower() not in _QUERY_STOPWORDS
    ]
    if not tokens:
        return 0.0

    path_lower = file_path.lower()
    content_lower = content.lower()
    matched_path = sum(1 for t in tokens if t in path_lower)
    matched_content = sum(1 for t in tokens if t in content_lower)

    path_ratio = matched_path / len(tokens)
    content_ratio = matched_content / len(tokens)
    return min(0.15, (path_ratio * 0.08) + (content_ratio * 0.07))


_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")


def _expand_identifier_tokens(tok: str) -> List[str]:
    """Expand camelCase and snake_case identifiers into searchable sub-tokens while keeping the original."""
    out = [tok]
    for seg in re.split(r"[_.]+", tok):
        if len(seg) >= 2 and seg != tok:
            out.append(seg)
        parts = _CAMEL_SPLIT_RE.findall(seg)
        if len(parts) > 1:
            for p in parts:
                if len(p) >= 2:
                    out.append(p)
    return out


def compute_symbol_bonus(query: str, symbol: str, file_path: str = "", modality: str = "code") -> float:
    if not symbol or modality != "code":
        return 0.0
    if file_path.lower().endswith((".md", ".mdx", ".txt")):
        return 0.0
    q_tokens = {
        t.lower()
        for raw in re.findall(r"[a-zA-Z0-9_]{3,}", query)
        for t in _expand_identifier_tokens(raw)
        if t.lower() not in _QUERY_STOPWORDS and len(t) >= 3
    }
    if not q_tokens:
        return 0.0
    sym_lower = symbol.lower()
    sym_tokens = {
        t.lower()
        for raw in re.findall(r"[a-zA-Z0-9_]{2,}", symbol)
        for t in _expand_identifier_tokens(raw)
    }
    matched = sum(1 for qt in q_tokens if qt in sym_tokens or qt in sym_lower)
    if not matched:
        return 0.0
    return min(0.03, 0.03 * (matched / len(q_tokens)))


def _build_fts5_query(query: str) -> str:
    raw_tokens = re.findall(r"[a-zA-Z0-9_.]{2,}", query)
    seen: Set[str] = set()
    clean_tokens: List[str] = []
    for raw in raw_tokens:
        for tok in _expand_identifier_tokens(raw):
            low = tok.lower()
            if low in _QUERY_STOPWORDS or len(tok) < 2:
                continue
            if low not in seen:
                seen.add(low)
                safe_tok = tok.replace('"', '""')
                clean_tokens.append(f'"{safe_tok}"')
    return " OR ".join(clean_tokens[:16])


def search_repository(
    repo_path: str,
    query: str,
    top_k: int = 5,
    backend: str = "auto",
    custom_db_path: Optional[str] = None,
    auto_index: bool = True,
    max_chunks_per_file: int = 2,
    modality: Optional[str] = None,
    enable_vlm: bool = False,
    embed_budget_seconds: Optional[float] = None,
    max_files_guard: Optional[int] = None,
    path_prefix: Optional[str] = None,
) -> List[SearchHit]:
    if auto_index:
        index_repository(
            repo_path,
            backend=backend,
            custom_db_path=custom_db_path,
            enable_vlm=enable_vlm,
            keep_embedder_warm=True,
            embed_budget_seconds=embed_budget_seconds,
            max_files_guard=max_files_guard,
        )

    db_path = get_repo_db_path(repo_path, custom_db_path)
    if not db_path.exists():
        return []

    t_db0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        if _needs_schema_migration(conn):
            conn.close()
            index_repository(
                repo_path,
                backend=backend,
                force_reindex=True,
                custom_db_path=custom_db_path,
                enable_vlm=enable_vlm,
                keep_embedder_warm=True,
            )
            t_db0 = time.perf_counter()
            conn = sqlite3.connect(str(db_path), timeout=30.0)

        meta_rows, full_matrix, vec_cache_hit = _load_cached_vectors(db_path, conn)
        if not meta_rows:
            return []

        bm25_ranks: Dict[int, int] = {}
        fts_query = _build_fts5_query(query)
        if fts_query:
            try:
                fts_rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts, 2.0, 1.5, 1.0) AS score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT 100;
                    """,
                    (fts_query,),
                ).fetchall()
                for rank_idx, (cid, _) in enumerate(fts_rows, 1):
                    bm25_ranks[int(cid)] = rank_idx
            except sqlite3.OperationalError:
                bm25_ranks = {}
    finally:
        conn.close()
    db_ms = (time.perf_counter() - t_db0) * 1000.0

    # Apply optional modality and path_prefix filters against cached metadata + matrix
    norm_prefix = path_prefix.replace("\\", "/").strip("/") if path_prefix else None
    if modality or norm_prefix:
        keep_indices: List[int] = []
        valid_rows: List[Tuple[Any, ...]] = []
        for i, row in enumerate(meta_rows):
            row_fp = row[1]
            row_mod = row[7] or "code"
            if modality and row_mod != modality:
                continue
            if norm_prefix and not (row_fp == norm_prefix or row_fp.startswith(norm_prefix + "/")):
                continue
            keep_indices.append(i)
            valid_rows.append(row)
        if not valid_rows:
            return []
        cand_matrix = full_matrix[keep_indices]
    else:
        valid_rows = meta_rows
        cand_matrix = full_matrix

    t_q0 = time.perf_counter()
    embedder = _get_cached_embedder(backend)
    q_vec = embedder.encode([query])[0]
    embed_query_ms = (time.perf_counter() - t_q0) * 1000.0

    t_sc0 = time.perf_counter()
    if cand_matrix.shape[1] != q_vec.shape[0]:
        return []
    semantic_scores = cand_matrix @ q_vec

    # Compute 1-based vector rank per chunk_id
    order = np.argsort(-semantic_scores)
    vec_ranks: Dict[int, int] = {}
    for rank_idx, row_idx in enumerate(order, 1):
        vec_ranks[int(valid_rows[int(row_idx)][0])] = rank_idx

    rrf_k = 60.0
    max_rrf = (0.65 / (rrf_k + 1.0)) + (0.35 / (rrf_k + 1.0))

    scored_candidates: List[SearchHit] = []
    for idx, row in enumerate(valid_rows):
        chunk_id, file_path, abs_path, start_line, end_line, symbol, content, row_modality, row_page = row
        cid = int(chunk_id)
        sem_score = float(semantic_scores[idx])
        v_rank = vec_ranks[cid]
        b_rank = bm25_ranks.get(cid)

        rrf = 0.65 / (rrf_k + v_rank)
        if b_rank is not None:
            rrf += 0.35 / (rrf_k + b_rank)
        norm_rrf = rrf / max_rrf

        lex_bonus = min(0.10, compute_lexical_bonus(query, file_path, content))
        sym_bonus = compute_symbol_bonus(query, symbol or "", file_path=file_path, modality=row_modality or "code")
        prio_adj = _source_priority_adjustment(query, file_path, row_modality or "code") if not modality else 0.0
        hybrid_score = round((0.65 * sem_score) + (0.25 * norm_rrf) + lex_bonus + sym_bonus + prio_adj, 4)

        scored_candidates.append(
            SearchHit(
                file_path=file_path,
                abs_path=abs_path,
                start_line=start_line,
                end_line=end_line,
                content=content,
                semantic_score=round(sem_score, 4),
                hybrid_score=hybrid_score,
                symbol=symbol or "",
                bm25_rank=b_rank,
                modality=row_modality or "code",
                page=row_page,
            )
        )

    scored_candidates.sort(key=lambda h: h.hybrid_score, reverse=True)

    selected: List[SearchHit] = []
    per_file_counts: Dict[str, int] = {}
    overflow: List[SearchHit] = []

    for hit in scored_candidates:
        count = per_file_counts.get(hit.file_path, 0)
        if count < max_chunks_per_file:
            selected.append(hit)
            per_file_counts[hit.file_path] = count + 1
            if len(selected) >= top_k:
                break
        else:
            overflow.append(hit)

    if len(selected) < top_k:
        for hit in overflow:
            selected.append(hit)
            if len(selected) >= top_k:
                break

    score_ms = (time.perf_counter() - t_sc0) * 1000.0
    log_event(
        "search",
        repo=str(Path(repo_path).resolve()),
        stages_ms={"db_ms": db_ms, "embed_query_ms": embed_query_ms, "score_ms": score_ms},
        meta={
            "backend": embedder.active_backend or backend,
            "modality": modality or "all",
            "path_prefix": norm_prefix or "",
            "candidates": len(valid_rows),
            "hits": len(selected),
            "vec_cache_hit": vec_cache_hit,
        },
    )

    return selected


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def compute_coverage(
    repo_path: str,
    custom_db_path: Optional[str] = None,
    list_limit: int = 20,
) -> Dict[str, Any]:
    """
    Deterministic, measured indexing coverage (no estimation).

    Re-scans the repository from disk (no embedding) and compares it against the SQLite index:
    a file only counts as 'fully indexed' when its SHA-256 matches the DB AND the number of
    chunks stored equals the number the scanner produces right now.
    """
    root = Path(repo_path).resolve()
    scan = scan_repository(str(root))
    db_path = get_repo_db_path(str(root), custom_db_path)

    db_hashes: Dict[str, str] = {}
    db_chunk_counts: Dict[str, int] = {}
    meta: Dict[str, str] = {}
    if db_path.exists():
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            db_hashes = dict(conn.execute("SELECT file_path, file_hash FROM files;").fetchall())
            db_chunk_counts = dict(
                conn.execute("SELECT file_path, COUNT(*) FROM chunks GROUP BY file_path;").fetchall()
            )
            meta = dict(conn.execute("SELECT key, value FROM meta;").fetchall())
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    expected_chunk_counts: Dict[str, int] = {}
    for c in scan.chunks:
        expected_chunk_counts[c.file_path] = expected_chunk_counts.get(c.file_path, 0) + 1

    fully_indexed: List[str] = []
    stale: List[str] = []
    missing: List[str] = []
    incomplete: List[str] = []
    for f in scan.files:
        if f.rel_path not in db_hashes:
            missing.append(f.rel_path)
        elif db_hashes[f.rel_path] != f.file_hash:
            stale.append(f.rel_path)
        elif db_chunk_counts.get(f.rel_path, 0) != expected_chunk_counts.get(f.rel_path, 0):
            incomplete.append(f.rel_path)
        else:
            fully_indexed.append(f.rel_path)

    on_disk = {f.rel_path for f in scan.files}
    orphaned = sorted(set(db_hashes) - on_disk)

    unreadable_reasons = ("too_large", "binary", "read_error")
    unreadable = {r: scan.skipped.get(r, []) for r in unreadable_reasons if scan.skipped.get(r)}
    unreadable_total = sum(len(v) for v in unreadable.values())
    eligible = len(scan.files) + unreadable_total

    ext_counter: Dict[str, int] = {}
    for rel in scan.skipped.get("unsupported_ext", []):
        ext = Path(rel).suffix.lower() or "(no extension)"
        ext_counter[ext] = ext_counter.get(ext, 0) + 1
    unsupported_top = sorted(ext_counter.items(), key=lambda kv: kv[1], reverse=True)[:10]

    truncated_chunks = [c for c in scan.chunks if c.truncated]
    truncated_files = sorted({c.file_path for c in truncated_chunks})

    backend = meta.get("backend", "")
    degraded = "lexical-hash" in backend

    coverage_pct = round(100.0 * len(fully_indexed) / eligible, 1) if eligible else 100.0
    if not db_path.exists() or not db_hashes:
        verdict = "NOT_INDEXED"
    elif len(fully_indexed) == eligible and not orphaned and not degraded:
        verdict = "COMPLETE"
    else:
        verdict = "INCOMPLETE"

    return {
        "repo_root": str(root),
        "db_path": str(db_path),
        "verdict": verdict,
        "coverage_pct": coverage_pct,
        "eligible_files": eligible,
        "fully_indexed_files": len(fully_indexed),
        "stale_files": stale[:list_limit],
        "missing_files": missing[:list_limit],
        "incomplete_files": incomplete[:list_limit],
        "orphaned_db_files": orphaned[:list_limit],
        "unreadable_files": {k: v[:list_limit] for k, v in unreadable.items()},
        "skipped_counts": {k: len(v) for k, v in scan.skipped.items()},
        "unsupported_ext_top": unsupported_top,
        "chunks_expected": len(scan.chunks),
        "chunks_in_db": sum(db_chunk_counts.values()),
        "truncated_chunks": len(truncated_chunks),
        "truncated_files": truncated_files[:list_limit],
        "backend": backend or "(unknown)",
        "degraded_backend": degraded,
        "schema_version": meta.get("schema_version", "1"),
    }


def list_caches() -> List[Dict[str, Any]]:
    cache_dir = _resolve_writable_cache_dir()
    items: List[Dict[str, Any]] = []
    for db_file in sorted(cache_dir.glob("*.db")):
        size_bytes = db_file.stat().st_size
        for sidecar in (db_file.with_name(db_file.name + "-wal"), db_file.with_name(db_file.name + "-shm")):
            if sidecar.exists():
                size_bytes += sidecar.stat().st_size

        meta: Dict[str, str] = {}
        file_count = 0
        chunk_count = 0
        conn = sqlite3.connect(str(db_file), timeout=10.0)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta;").fetchall())
            file_count = conn.execute("SELECT COUNT(*) FROM files;").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
        except sqlite3.Error:
            pass
        finally:
            conn.close()

        items.append(
            {
                "db_name": db_file.name,
                "db_path": str(db_file),
                "repo_root": meta.get("repo_root", "(unknown)"),
                "file_count": file_count,
                "chunk_count": chunk_count,
                "size_bytes": size_bytes,
                "size_human": _format_bytes(size_bytes),
                "schema_version": meta.get("schema_version", "1"),
                "backend": meta.get("backend", "(unknown)"),
                "last_indexed": meta.get("last_indexed", ""),
            }
        )
    return items


def clean_caches(
    repo_path: Optional[str] = None,
    clean_all: bool = False,
) -> Dict[str, Any]:
    cache_dir = _resolve_writable_cache_dir()
    targets: List[Path] = []

    if clean_all:
        targets = sorted(cache_dir.glob("*.db"))
    elif repo_path:
        target = get_repo_db_path(repo_path)
        if target.exists():
            targets = [target]
    else:
        raise ValueError("Provide either repo_path or clean_all=True.")

    deleted_files: List[str] = []
    freed_bytes = 0
    for db_file in targets:
        _invalidate_vector_cache(db_file)
        for candidate in (
            db_file,
            db_file.with_name(db_file.name + "-wal"),
            db_file.with_name(db_file.name + "-shm"),
        ):
            if candidate.exists():
                sz = candidate.stat().st_size
                candidate.unlink()
                deleted_files.append(str(candidate))
                freed_bytes += sz

    return {
        "deleted_files": deleted_files,
        "deleted_count": len(targets),
        "freed_bytes": freed_bytes,
        "freed_human": _format_bytes(freed_bytes),
    }
