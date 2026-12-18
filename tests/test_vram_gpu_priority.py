import unittest
from unittest.mock import MagicMock, patch

from indexer import JinaCodeEmbedder, evict_ollama_vram


class TestVramAndGpuPriority(unittest.TestCase):
    def test_evict_ollama_vram_unloads_running_models_from_ps(self):
        session = MagicMock()
        ps_resp = MagicMock()
        ps_resp.status_code = 200
        ps_resp.json.return_value = {
            "models": [
                {"name": "qwen3.5-4b-code:latest"},
                {"name": "qwen2.5vl:3b"},
            ]
        }
        empty_resp = MagicMock()
        empty_resp.status_code = 200
        empty_resp.json.return_value = {"models": []}
        gen_resp = MagicMock()
        gen_resp.status_code = 200
        session.get.side_effect = [ps_resp, empty_resp]
        session.post.return_value = gen_resp

        evicted = evict_ollama_vram(session=session)
        self.assertEqual(evicted, ["qwen3.5-4b-code:latest", "qwen2.5vl:3b"])
        self.assertEqual(session.post.call_count, 2)
        for call in session.post.call_args_list:
            payload = call.kwargs["json"]
            self.assertEqual(payload["keep_alive"], 0)
            self.assertEqual(payload["prompt"], "")
        # Should re-poll /api/ps to confirm VRAM release
        self.assertGreaterEqual(session.get.call_count, 2)

    def test_auto_backend_prefers_torch_when_cuda_available(self):
        emb = JinaCodeEmbedder(backend="auto")

        def fake_init_torch():
            emb.active_backend = "torch (jinaai/jina-embeddings-v2-base-code on cuda)"

        with (
            patch.object(emb, "_has_cached_onnx_fp16", return_value=False),
            patch("torch.cuda.is_available", return_value=True),
            patch("indexer.evict_ollama_vram") as mock_evict,
            patch.object(emb, "_init_torch", side_effect=fake_init_torch) as mock_torch,
            patch.object(emb, "_is_ollama_model_available", return_value=True) as mock_ollama,
        ):
            emb._ensure_ready()

        mock_evict.assert_called_once()
        mock_torch.assert_called_once()
        mock_ollama.assert_not_called()
        self.assertTrue(emb.active_backend.startswith("torch"))

    def test_auto_backend_falls_back_to_ollama_if_torch_cache_missing(self):
        emb = JinaCodeEmbedder(backend="auto")

        with (
            patch.object(emb, "_has_cached_onnx_fp16", return_value=False),
            patch("torch.cuda.is_available", return_value=True),
            patch("indexer.evict_ollama_vram"),
            patch.object(emb, "_init_torch", side_effect=OSError("not cached")),
            patch.object(emb, "_is_ollama_model_available", return_value=True),
        ):
            emb._ensure_ready()

        self.assertTrue(emb.active_backend.startswith("ollama"))

    def test_auto_backend_prefers_cached_onnx_fp16_when_cuda_available(self):
        emb = JinaCodeEmbedder(backend="auto")

        def fake_init_onnx():
            emb.active_backend = "onnx-fp16 (jinaai/jina-embeddings-v2-base-code; CUDAExecutionProvider)"

        with (
            patch.object(emb, "_has_cached_onnx_fp16", return_value=True),
            patch.object(emb, "_init_onnx", side_effect=fake_init_onnx) as mock_onnx,
            patch.object(emb, "_init_torch") as mock_torch,
        ):
            emb._ensure_ready()

        mock_onnx.assert_called_once()
        mock_torch.assert_not_called()
        self.assertTrue(emb.active_backend.startswith("onnx-fp16"))


if __name__ == "__main__":
    unittest.main()
