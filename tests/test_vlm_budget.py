import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from indexer import index_repository
from multimodal import caption_images_batch
from telemetry import read_recent_events


class TestVlmBudget(unittest.TestCase):
    def _make_png(self, path: Path) -> Path:
        Image.new("RGB", (64, 64), color=(50, 100, 150)).save(path, format="PNG")
        return path

    def test_caption_images_batch_stops_when_budget_exceeded_and_evicts_vlm(self):
        unloaded = []

        def fake_post(url, json=None, timeout=None):
            if json.get("keep_alive") == 0 and json.get("prompt") == "":
                unloaded.append(True)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"response": "Caption text"}
            return resp

        session = MagicMock()
        session.post.side_effect = fake_post

        # perf_counter sequence: start=0.0, before item 0=0.1, before item 1=5.0 (> budget 2.0)
        ticks = iter([0.0, 0.1, 5.0])

        with tempfile.TemporaryDirectory() as tmp:
            p1 = self._make_png(Path(tmp) / "a.png")
            p2 = self._make_png(Path(tmp) / "b.png")
            with patch("multimodal.time.perf_counter", side_effect=lambda: next(ticks)):
                caps = caption_images_batch(
                    [
                        {"image_source": p1, "context": "img 1"},
                        {"image_source": p2, "context": "img 2"},
                    ],
                    budget_seconds=2.0,
                    session=session,
                )

        self.assertEqual(caps, ["Caption text", None])
        self.assertEqual(len(unloaded), 1)

    def test_index_repository_forwards_vlm_budget_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            self._make_png(repo / "fig1.png")
            self._make_png(repo / "fig2.png")
            db_path = Path(tmp) / "idx.db"
            log_path = Path(tmp) / "tel.jsonl"

            with (
                patch("multimodal.caption_images_batch", return_value=["Caption 1", None]) as mock_vlm,
                patch.dict("os.environ", {"LOCAL_RAG_LOG_PATH": str(log_path)}),
            ):
                index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=True,
                    vlm_budget_seconds=15.0,
                )

            self.assertEqual(mock_vlm.call_args.kwargs.get("budget_seconds"), 15.0)
            events = read_recent_events(limit=5, log_path=log_path)
            self.assertTrue(
                any("vlm_partial_or_offline" in (e.get("meta") or {}).get("fallbacks", []) for e in events)
            )


if __name__ == "__main__":
    unittest.main()
