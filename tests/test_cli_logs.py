import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

import cli
from telemetry import log_event


class TestCliLogs(unittest.TestCase):
    def test_cli_logs_prints_bottleneck_summary_and_recent_events(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test.log.jsonl"
            log_event(
                "index",
                repo="C:/AI/DemoRepo",
                stages_ms={"scan_ms": 120.0, "vlm_ms": 300.0, "embed_ms": 1800.0, "db_ms": 40.0},
                meta={"backend": "torch (cuda)", "fallbacks": ["vlm_partial_or_offline"]},
                log_path=log_path,
            )
            with patch.dict("os.environ", {"LOCAL_RAG_LOG_PATH": str(log_path)}):
                result = runner.invoke(cli.app, ["logs", "--limit", "10"])

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("embed_ms", result.output)
            self.assertIn("DemoRepo", result.output)
            self.assertIn("vlm_partial_or_offline", result.output)

    def test_cli_index_no_vlm_passes_enable_vlm_false(self):
        from types import SimpleNamespace

        runner = CliRunner()
        fake_stats = SimpleNamespace(
            repo_root="/tmp/demo",
            db_path="/tmp/demo.db",
            sync_mode="full-sha256",
            backend_used="torch",
            total_files=1,
            indexed_files=1,
            skipped_unchanged_files=0,
            removed_files=0,
            total_chunks=2,
            new_chunks_embedded=2,
            elapsed_seconds=0.1,
        )
        fake_cov = {
            "verdict": "COMPLETE",
            "coverage_pct": 100.0,
            "fully_indexed_files": 1,
            "eligible_files": 1,
            "chunks_in_db": 2,
            "chunks_expected": 2,
            "truncated_chunks": 0,
            "backend": "torch",
            "degraded_backend": False,
            "skipped_counts": {},
            "stale_files": [],
            "missing_files": [],
            "incomplete_files": [],
            "orphaned_db_files": [],
            "truncated_files": [],
            "unreadable_files": {},
            "unsupported_ext_top": [],
        }
        with (
            patch("cli.index_repository", return_value=fake_stats) as mock_idx,
            patch("cli.compute_coverage", return_value=fake_cov),
        ):
            result = runner.invoke(cli.app, ["index", ".", "--no-vlm"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertFalse(mock_idx.call_args.kwargs["enable_vlm"])


if __name__ == "__main__":
    unittest.main()
