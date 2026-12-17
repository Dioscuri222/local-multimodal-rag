import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import requests
from PIL import Image

from multimodal import (
    DEFAULT_VLM_MODEL,
    caption_images_batch,
    parse_image_file,
    prepare_image_base64,
)


class TestVLMCaptioner(unittest.TestCase):
    def _make_png(self, path: Path, size=(1600, 800)) -> Path:
        img = Image.new("RGB", size, color=(40, 90, 160))
        img.save(path, format="PNG")
        return path

    def test_prepare_image_base64_resizes_large_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._make_png(Path(tmp) / "wide.png", size=(2000, 1000))
            b64, orig_size = prepare_image_base64(p)
            self.assertEqual(orig_size, (2000, 1000))
            self.assertTrue(len(b64) > 50)

            # Decode and verify default resized dimensions <= 768
            import base64

            raw = base64.b64decode(b64)
            with Image.open(io.BytesIO(raw)) as resized:
                self.assertLessEqual(max(resized.size), 768)

    def test_caption_images_batch_enforces_vram_handoff_order(self):
        events = []

        def fake_unload_embedder():
            events.append("unload_embedder")

        def fake_post(url, json=None, timeout=None):
            if json.get("keep_alive") == 0 and json.get("prompt") == "":
                events.append("unload_vlm")
            else:
                events.append(f"caption:{json.get('model')}")
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"response": "A blue architecture diagram showing data flow."}
            return resp

        session = MagicMock()
        session.post.side_effect = fake_post

        with tempfile.TemporaryDirectory() as tmp:
            p1 = self._make_png(Path(tmp) / "a.png", size=(128, 128))
            p2 = self._make_png(Path(tmp) / "b.png", size=(128, 128))

            captions = caption_images_batch(
                [
                    {"image_source": p1, "context": "Figure 1"},
                    {"image_source": p2, "context": "Figure 2"},
                ],
                model="qwen2.5vl:3b",
                unload_embedder_fn=fake_unload_embedder,
                session=session,
            )

            self.assertEqual(len(captions), 2)
            self.assertIn("architecture diagram", captions[0])
            self.assertEqual(events[0], "unload_embedder")
            self.assertEqual(events[1], "caption:qwen2.5vl:3b")
            self.assertEqual(events[2], "caption:qwen2.5vl:3b")
            self.assertEqual(events[-1], "unload_vlm")

    def test_caption_images_batch_short_circuits_when_ollama_offline(self):
        session = MagicMock()
        session.post.side_effect = requests.ConnectionError("Ollama offline")

        with tempfile.TemporaryDirectory() as tmp:
            p1 = self._make_png(Path(tmp) / "a.png", size=(64, 64))
            p2 = self._make_png(Path(tmp) / "b.png", size=(64, 64))

            captions = caption_images_batch(
                [
                    {"image_source": p1, "context": "img 1"},
                    {"image_source": p2, "context": "img 2"},
                ],
                session=session,
            )
            self.assertEqual(captions, [None, None])
            # Should stop after first failure instead of retrying every image
            self.assertEqual(session.post.call_count, 1)

    def test_parse_image_file_fallback_without_vlm(self):
        self.assertEqual(DEFAULT_VLM_MODEL, "qwen3-vl:4b")
        with tempfile.TemporaryDirectory() as tmp:
            p = self._make_png(Path(tmp) / "system_flow.png", size=(320, 240))
            chunk = parse_image_file(p, "docs/system_flow.png", "himg", caption=None, alt="System Flow")
            self.assertEqual(chunk.modality, "image")
            self.assertIn("system_flow.png", chunk.content)
            self.assertIn("320x240", chunk.content)
            self.assertIn("System Flow", chunk.content)

    def test_caption_images_batch_uses_sqlite_vlm_cache_and_kv_options(self):
        import sqlite3
        from indexer import init_db

        calls = []

        def fake_unload_embedder():
            calls.append("unload_embedder")

        def fake_post(url, json=None, timeout=None):
            calls.append(json)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"response": "Cached diagram caption."}
            return resp

        session = MagicMock()
        session.post.side_effect = fake_post

        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(":memory:")
            init_db(conn)
            p1 = self._make_png(Path(tmp) / "diagram.png", size=(128, 128))

            # First run: cache miss -> calls Ollama with static system + num_ctx=2048
            first = caption_images_batch(
                [{"image_source": p1, "context": "Architecture"}],
                model="qwen3-vl:4b",
                unload_embedder_fn=fake_unload_embedder,
                session=session,
                cache_conn=conn,
            )
            self.assertEqual(first, ["Cached diagram caption."])
            gen_calls = [c for c in calls if isinstance(c, dict) and c.get("prompt") != ""]
            self.assertEqual(len(gen_calls), 1)
            self.assertIn("system", gen_calls[0])
            self.assertEqual(gen_calls[0]["options"]["num_ctx"], 2048)
            self.assertEqual(gen_calls[0]["options"]["num_predict"], 512)
            self.assertEqual(gen_calls[0]["keep_alive"], "2m")

            # Second run: cache hit -> 0 Ollama calls, 0 embedder unloads
            calls.clear()
            second = caption_images_batch(
                [{"image_source": p1, "context": "Architecture"}],
                model="qwen3-vl:4b",
                unload_embedder_fn=fake_unload_embedder,
                session=session,
                cache_conn=conn,
            )
            self.assertEqual(second, ["Cached diagram caption."])
            self.assertEqual(calls, [])
            conn.close()


if __name__ == "__main__":
    unittest.main()
