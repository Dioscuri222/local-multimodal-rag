import os
import time
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urlparse

import numpy as np
import requests


def _is_allowed_remote_url(url: str) -> bool:
    """Enforce HTTPS for remote endpoints; allow plain HTTP only for localhost testing."""
    parsed = urlparse(url.strip())
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return True
    return False


@dataclass
class RemoteGPUConfig:
    base_url: str
    token: str = ""
    min_chunks: int = 32
    batch_size: int = 128
    timeout_seconds: float = 60.0


def get_remote_config(
    override_url: Optional[str] = None,
    override_token: Optional[str] = None,
) -> Optional[RemoteGPUConfig]:
    raw_url = (override_url or os.environ.get("LOCAL_RAG_REMOTE_URL", "")).strip().rstrip("/")
    if not raw_url:
        return None
    if not _is_allowed_remote_url(raw_url):
        raise ValueError(
            "LOCAL_RAG_REMOTE_URL must use https:// (http:// is allowed only for localhost/127.0.0.1)."
        )
    token = (override_token if override_token is not None else os.environ.get("LOCAL_RAG_REMOTE_TOKEN", "")).strip()
    try:
        min_chunks = max(1, int(os.environ.get("LOCAL_RAG_REMOTE_MIN_CHUNKS", "32")))
    except ValueError:
        min_chunks = 32
    try:
        batch_size = max(8, int(os.environ.get("LOCAL_RAG_REMOTE_BATCH_SIZE", "128")))
    except ValueError:
        batch_size = 128
    return RemoteGPUConfig(
        base_url=raw_url,
        token=token,
        min_chunks=min_chunks,
        batch_size=batch_size,
    )


class RemoteGPUClient:
    """HTTPS client for optional Google Colab G4 (96GB VRAM) GPU offload worker."""

    def __init__(self, config: RemoteGPUConfig, session: Optional[requests.Session] = None):
        self.config = config
        self._session = session or requests.Session()
        self._health_cached_ok: Optional[bool] = None
        self._health_checked_at: float = 0.0

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        return headers

    def health_check(self, timeout: float = 3.0, cache_ttl: float = 30.0) -> bool:
        now = time.monotonic()
        if self._health_cached_ok is not None and (now - self._health_checked_at) < cache_ttl:
            return self._health_cached_ok
        try:
            resp = self._session.get(
                f"{self.config.base_url}/health",
                headers=self._headers(),
                timeout=timeout,
            )
            ok = resp.status_code == 200
        except Exception:
            ok = False
        self._health_cached_ok = ok
        self._health_checked_at = now
        return ok

    def embed(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        bs = batch_size or self.config.batch_size
        req_timeout = timeout or self.config.timeout_seconds
        all_vecs: List[np.ndarray] = []

        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            resp = self._session.post(
                f"{self.config.base_url}/v1/embed",
                headers=self._headers(),
                json={"texts": batch},
                timeout=req_timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            vecs = np.asarray(payload["embeddings"], dtype=np.float32)
            if vecs.ndim != 2 or vecs.shape != (len(batch), 768):
                raise ValueError(
                    f"Remote GPU worker returned shape {vecs.shape}; expected ({len(batch)}, 768)"
                )
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            all_vecs.append((vecs / norms).astype(np.float32))

        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def caption_image(
        self,
        image_b64: str,
        prompt: str,
        timeout: float = 45.0,
    ) -> Optional[str]:
        resp = self._session.post(
            f"{self.config.base_url}/v1/caption",
            headers=self._headers(),
            json={"image_b64": image_b64, "prompt": prompt},
            timeout=timeout,
        )
        resp.raise_for_status()
        caption = (resp.json().get("caption") or "").strip()
        return caption or None
