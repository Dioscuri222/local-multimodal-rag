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


if __name__ == "__main__":
    unittest.main()
