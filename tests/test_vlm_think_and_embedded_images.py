import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from PIL import Image

from indexer import compute_coverage, index_repository
from multimodal import caption_images_batch, extract_pdf_image_bytes, parse_pdf_file, strip_vlm_thinking
from telemetry import read_recent_events


class TestVlmThinkAndEmbeddedImages(unittest.TestCase):
    def _make_pdf_with_image(self, pdf_path: Path) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Pipeline Diagram\nFigure 1 illustrates stage handoff.")
        img = Image.new("RGB", (64, 64), color=(15, 160, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        page.insert_image(pymupdf.Rect(50, 100, 150, 200), stream=buf.getvalue())
        doc.save(str(pdf_path))
        doc.close()

    def test_vlm_payload_disables_think_and_strips_think_tags(self):
        self.assertEqual(strip_vlm_thinking("<think>reasoning</think>Clean caption."), "Clean caption.")

        captured_payloads = []

        def fake_post(url, json=None, timeout=None):
            captured_payloads.append(json)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"response": "<think>checking chart</think>Bar chart of Q1 latency."}
            return resp

        session = MagicMock()
        session.post.side_effect = fake_post

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chart.png"
            Image.new("RGB", (64, 64), color=(20, 40, 60)).save(p, format="PNG")
            caps = caption_images_batch([{"image_source": p, "context": "Latency"}], session=session)

        self.assertEqual(caps, ["Bar chart of Q1 latency."])
        self.assertFalse(captured_payloads[0].get("think"))

    def test_pdf_embedded_image_creates_deterministic_chunk_and_vlm_enrichment(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            pdf_path = repo / "arch.pdf"
            self._make_pdf_with_image(pdf_path)

            chunks, img_refs = parse_pdf_file(pdf_path, "arch.pdf", "h1")
            pdf_img_chunks = [c for c in chunks if c.modality == "image"]
            self.assertEqual(len(pdf_img_chunks), 1)
            self.assertEqual(pdf_img_chunks[0].page, 1)
            self.assertIn("xref_", pdf_img_chunks[0].symbol)

            raw_bytes = extract_pdf_image_bytes(pdf_path, img_refs[0]["xref"])
            self.assertIsNotNone(raw_bytes)
            self.assertGreater(len(raw_bytes), 20)

            db_path = Path(tmp) / "idx.db"
            log_path = Path(tmp) / "telemetry.jsonl"
            with (
                patch("multimodal.caption_images_batch", return_value=["Flowchart of stage handoff"]) as mock_vlm,
                patch.dict("os.environ", {"LOCAL_RAG_LOG_PATH": str(log_path)}),
            ):
                index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=True,
                )

            mock_vlm.assert_called_once()
            items = mock_vlm.call_args.args[0]
            self.assertEqual(len(items), 1)
            self.assertIn("pdf_path", items[0])
            self.assertIn("xref", items[0])

            cov = compute_coverage(str(repo), custom_db_path=str(db_path))
            self.assertEqual(cov["coverage_pct"], 100.0)
            self.assertEqual(cov["fully_indexed_files"], cov["eligible_files"])
            self.assertEqual(cov["chunks_in_db"], cov["chunks_expected"])
            self.assertTrue(cov["degraded_backend"])

            events = read_recent_events(limit=10, log_path=log_path)
            self.assertTrue(any(e["event"] == "index" and "embed_ms" in e["stages_ms"] for e in events))


if __name__ == "__main__":
    unittest.main()
