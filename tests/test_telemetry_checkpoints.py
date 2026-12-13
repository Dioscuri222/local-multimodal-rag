import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from indexer import index_repository
from telemetry import read_recent_events


class TestTelemetryCheckpoints(unittest.TestCase):
    def test_index_repository_emits_streaming_stage_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("def hello():\n    return 42\n", encoding="utf-8")
            db_path = Path(tmp) / "idx.db"
            log_path = Path(tmp) / "checkpoints.jsonl"

            with patch.dict("os.environ", {"LOCAL_RAG_LOG_PATH": str(log_path)}):
                index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=False,
                )

            events = read_recent_events(limit=20, log_path=log_path)
            stages = [
                (e.get("meta") or {}).get("stage")
                for e in events
                if e.get("event") == "index_stage"
            ]
            self.assertIn("scan_done", stages)
            self.assertIn("embed_start", stages)
            self.assertEqual(events[-1]["event"], "index")


if __name__ == "__main__":
    unittest.main()
