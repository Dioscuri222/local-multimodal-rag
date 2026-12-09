import json
import tempfile
import unittest
from pathlib import Path

from telemetry import log_event, read_recent_events, summarize_bottlenecks


class TestTelemetry(unittest.TestCase):
    def test_log_event_writes_structured_jsonl_with_bottleneck(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "localrag.log.jsonl"
            entry = log_event(
                "index",
                repo="C:/repo/demo",
                stages_ms={"scan_ms": 120.5, "vlm_ms": 450.0, "embed_ms": 2300.2, "db_ms": 35.1},
                meta={"backend": "torch (cuda)", "chunks": 42, "fallbacks": []},
                log_path=log_path,
            )
            self.assertEqual(entry["event"], "index")
            self.assertEqual(entry["bottleneck_stage"], "embed_ms")
            self.assertGreater(entry["total_ms"], 2900.0)

            events = read_recent_events(limit=10, log_path=log_path)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["bottleneck_stage"], "embed_ms")
            self.assertEqual(events[0]["meta"]["backend"], "torch (cuda)")

    def test_log_rotation_enforces_max_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "small.log.jsonl"
            for i in range(15):
                log_event(
                    "search",
                    repo="C:/repo/demo",
                    stages_ms={"search_ms": 10.0 + i},
                    meta={"query_len": 20},
                    log_path=log_path,
                    max_bytes=600,
                )
            self.assertLessEqual(log_path.stat().st_size, 1200)
            events = read_recent_events(limit=50, log_path=log_path)
            self.assertGreaterEqual(len(events), 1)

    def test_summarize_bottlenecks_aggregates_stages_and_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "agg.log.jsonl"
            log_event(
                "index",
                repo="demo",
                stages_ms={"scan_ms": 100.0, "embed_ms": 900.0},
                meta={"fallbacks": ["vlm_offline"]},
                log_path=log_path,
            )
            log_event(
                "index",
                repo="demo",
                stages_ms={"scan_ms": 80.0, "embed_ms": 1100.0},
                meta={"fallbacks": ["vlm_offline"]},
                log_path=log_path,
            )
            summary = summarize_bottlenecks(read_recent_events(limit=20, log_path=log_path))
            self.assertEqual(summary["total_events"], 2)
            self.assertEqual(summary["top_bottleneck"], "embed_ms")
            self.assertEqual(summary["fallback_counts"]["vlm_offline"], 2)
            self.assertGreater(summary["avg_stage_ms"]["embed_ms"], 950.0)

    def test_log_event_respects_local_rag_log_path_off(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            fake_default = Path(tmp) / "should_not_exist.jsonl"
            with patch("telemetry.DEFAULT_LOG_PATH", fake_default), patch.dict(
                "os.environ", {"LOCAL_RAG_LOG_PATH": "off"}
            ):
                entry = log_event("index", repo="demo", stages_ms={"scan_ms": 10.0})
            self.assertEqual(entry["event"], "index")
            self.assertFalse(fake_default.exists())


if __name__ == "__main__":
    unittest.main()
