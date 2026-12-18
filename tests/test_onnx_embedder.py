import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from indexer import JinaCodeEmbedder


class TestOnnxEmbedder(unittest.TestCase):
    def test_onnx_output_is_768_dimensional_and_l2_normalized(self):
        embedder = JinaCodeEmbedder(backend="onnx-int8")
        embedder.active_backend = "onnx-int8 (test)"
        embedder._tokenizer = MagicMock(
            return_value={
                "input_ids": np.array([[1, 2, 0], [1, 2, 3]], dtype=np.int64),
                "attention_mask": np.array([[1, 1, 0], [1, 1, 1]], dtype=np.int64),
            }
        )
        session = MagicMock()
        session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
        ]
        session.run.return_value = [np.ones((2, 3, 768), dtype=np.float32)]
        embedder._onnx_session = session

        vectors = embedder._encode_onnx(["first", "second"])

        self.assertEqual(vectors.shape, (2, 768))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(2), atol=1e-6)
        np.testing.assert_allclose(vectors, np.full((2, 768), 1 / np.sqrt(768)), atol=1e-6)
        self.assertEqual(session.run.call_args.args[1]["input_ids"].dtype, np.int64)

    def test_invalid_onnx_output_shape_is_rejected(self):
        embedder = JinaCodeEmbedder(backend="onnx-int8")
        embedder._tokenizer = MagicMock(
            return_value={
                "input_ids": np.array([[1]], dtype=np.int64),
                "attention_mask": np.array([[1]], dtype=np.int64),
            }
        )
        session = MagicMock()
        session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
        ]
        session.run.return_value = [np.ones((1, 1, 384), dtype=np.float32)]
        embedder._onnx_session = session

        with self.assertRaisesRegex(ValueError, "expected \\[batch, sequence, 768\\]"):
            embedder._encode_onnx(["text"])

    def test_onnx_initialization_failure_falls_back_to_torch(self):
        embedder = JinaCodeEmbedder(backend="onnx-int8")

        def fake_init_torch():
            embedder.active_backend = "torch (test)"

        with (
            patch.object(embedder, "_init_onnx", side_effect=RuntimeError("runtime unavailable")),
            patch.object(embedder, "_init_torch", side_effect=fake_init_torch),
        ):
            embedder._ensure_ready()

        self.assertTrue(embedder.active_backend.startswith("torch"))
        self.assertIn("ONNX fallback: runtime unavailable", embedder.active_backend)

    def test_auto_onnx_uses_int8_and_cpu_provider_without_cuda(self):
        self._assert_onnx_provider(
            backend="onnx",
            available_providers=["CPUExecutionProvider"],
            quantization="int8",
            providers=["CPUExecutionProvider"],
        )

    def test_onnx_fp16_uses_cuda_provider_with_cpu_fallback(self):
        self._assert_onnx_provider(
            backend="onnx-fp16",
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            quantization="fp16",
            providers=[
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ],
        )

    def _assert_onnx_provider(self, backend, available_providers, quantization, providers):
        ort = MagicMock()
        ort.get_available_providers.return_value = available_providers
        session = MagicMock()
        session.get_providers.return_value = [providers[0]]
        ort.InferenceSession.return_value = session
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "jina_model"
            model_dir.mkdir()
            (model_dir / f"model-{quantization}.onnx").touch()
            with (
                patch.dict(
                    os.environ,
                    {"LOCAL_RAG_ONNX_CACHE": tmp},
                ),
                patch.dict(
                    "sys.modules",
                    {"onnxruntime": ort, "transformers": transformers, "torch": MagicMock()},
                ),
                patch("indexer.evict_ollama_vram"),
            ):
                embedder = JinaCodeEmbedder(backend=backend, hf_model="jina/model")
                embedder._init_onnx()

        self.assertEqual(ort.InferenceSession.call_args.kwargs["providers"], providers)

    def test_onnx_fp16_converts_loaded_model_proto(self):
        ort = MagicMock()
        ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = MagicMock()
        session.get_providers.return_value = ["CUDAExecutionProvider"]
        ort.InferenceSession.return_value = session
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()
        onnx_mod = MagicMock()
        loaded_proto = MagicMock(name="loaded_proto")
        fp16_proto = MagicMock(name="fp16_proto")
        onnx_mod.load.return_value = loaded_proto
        float16_mod = MagicMock()
        float16_mod.convert_float_to_float16.return_value = fp16_proto

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "jina_model"
            model_dir.mkdir()
            fp32_path = model_dir / "model.onnx"
            fp32_path.touch()
            with (
                patch.dict(os.environ, {"LOCAL_RAG_ONNX_CACHE": tmp}),
                patch.dict(
                    "sys.modules",
                    {
                        "onnx": onnx_mod,
                        "onnxruntime": ort,
                        "onnxruntime.transformers": MagicMock(),
                        "onnxruntime.transformers.float16": float16_mod,
                        "transformers": transformers,
                        "torch": MagicMock(),
                    },
                ),
                patch("indexer.evict_ollama_vram"),
            ):
                embedder = JinaCodeEmbedder(backend="onnx-fp16", hf_model="jina/model")
                embedder._init_onnx()

        onnx_mod.load.assert_called_once_with(str(fp32_path))
        float16_mod.convert_float_to_float16.assert_called_once_with(loaded_proto, keep_io_types=True)
        onnx_mod.save.assert_called_once_with(fp16_proto, str(model_dir / "model-fp16.onnx"))

    def test_cached_onnx_init_does_not_import_torch(self):
        ort = MagicMock()
        ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = MagicMock()
        session.get_providers.return_value = ["CUDAExecutionProvider"]
        ort.InferenceSession.return_value = session
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "jina_model"
            model_dir.mkdir()
            (model_dir / "model-fp16.onnx").touch()
            with (
                patch.dict(os.environ, {"LOCAL_RAG_ONNX_CACHE": tmp}),
                patch.dict(
                    "sys.modules",
                    {"onnxruntime": ort, "transformers": transformers, "torch": None},
                ),
                patch("indexer.evict_ollama_vram"),
            ):
                embedder = JinaCodeEmbedder(backend="onnx-fp16", hf_model="jina/model")
                embedder._init_onnx()

        self.assertTrue(embedder.active_backend.startswith("onnx-fp16"))


if __name__ == "__main__":
    unittest.main()
