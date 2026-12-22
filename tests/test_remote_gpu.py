import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from indexer import JinaCodeEmbedder
from remote_gpu import RemoteGPUClient, RemoteGPUConfig, get_remote_config


class TestRemoteGPUOffload(unittest.TestCase):
    def test_https_enforced_except_localhost(self) -> None:
        with patch.dict(os.environ, {"LOCAL_RAG_REMOTE_URL": "http://example.com:8000"}, clear=False):
            with self.assertRaises(ValueError):
                get_remote_config()

        with patch.dict(os.environ, {"LOCAL_RAG_REMOTE_URL": "http://127.0.0.1:8000"}, clear=False):
            cfg = get_remote_config()
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg.base_url, "http://127.0.0.1:8000")

        with patch.dict(
            os.environ,
            {
                "LOCAL_RAG_REMOTE_URL": "https://demo.trycloudflare.com/",
                "LOCAL_RAG_REMOTE_TOKEN": "secret-tok",
                "LOCAL_RAG_REMOTE_MIN_CHUNKS": "16",
            },
            clear=False,
        ):
            cfg = get_remote_config()
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg.base_url, "https://demo.trycloudflare.com")
            self.assertEqual(cfg.token, "secret-tok")
            self.assertEqual(cfg.min_chunks, 16)

    def test_remote_embed_sends_bearer_and_normalizes(self) -> None:
        session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        raw_vec = [2.0] + [0.0] * 767
        mock_resp.json.return_value = {"embeddings": [raw_vec, raw_vec]}
        session.post.return_value = mock_resp

        client = RemoteGPUClient(
            RemoteGPUConfig(base_url="https://gpu.example.com", token="tok123"),
            session=session,
        )
        vecs = client.embed(["a", "b"])
        self.assertEqual(vecs.shape, (2, 768))
        self.assertAlmostEqual(float(np.linalg.norm(vecs[0])), 1.0, places=5)
        call_headers = session.post.call_args.kwargs["headers"]
        self.assertEqual(call_headers["Authorization"], "Bearer tok123")

    def test_hybrid_routing_and_local_fallback(self) -> None:
        cfg = RemoteGPUConfig(base_url="https://gpu.example.com", token="tok", min_chunks=4)
        fake_remote_vecs = np.ones((4, 768), dtype=np.float32)
        fake_remote_vecs /= np.linalg.norm(fake_remote_vecs, axis=1, keepdims=True)

        emb = JinaCodeEmbedder(backend="auto")
        emb.active_backend = "lexical-hash (offline fallback)"

        # Below min_chunks (1 query): must stay local, never call remote
        with (
            patch("indexer.get_remote_config", return_value=cfg),
            patch("indexer.RemoteGPUClient.embed", return_value=fake_remote_vecs) as mock_rem,
        ):
            small_vecs = emb.encode(["single query"])
            self.assertEqual(small_vecs.shape, (1, 768))
            mock_rem.assert_not_called()

        # At/above min_chunks (4 chunks): uses remote
        with (
            patch("indexer.get_remote_config", return_value=cfg),
            patch("indexer.RemoteGPUClient.embed", return_value=fake_remote_vecs) as mock_rem,
        ):
            big_vecs = emb.encode(["c1", "c2", "c3", "c4"])
            self.assertEqual(big_vecs.shape, (4, 768))
            mock_rem.assert_called_once()

        # Remote error: gracefully falls back to local without raising
        with (
            patch("indexer.get_remote_config", return_value=cfg),
            patch("indexer.RemoteGPUClient.embed", side_effect=RuntimeError("tunnel offline")),
        ):
            fb_vecs = emb.encode(["c1", "c2", "c3", "c4"])
            self.assertEqual(fb_vecs.shape, (4, 768))


if __name__ == "__main__":
    unittest.main()
