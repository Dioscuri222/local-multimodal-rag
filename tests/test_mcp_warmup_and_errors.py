import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import mcp_server
from indexer import IndexStats


class TestMcpWarmupAndErrors(unittest.TestCase):
    def test_local_rag_index_passes_safe_budget_and_skips_coverage_when_partial(self) -> None:
        fake_stats = IndexStats(
            repo_root="C:/fake",
            db_path="C:/fake.db",
            total_files=10,
            indexed_files=10,
            skipped_unchanged_files=0,
            removed_files=0,
            total_chunks=50,
            new_chunks_embedded=50,
            backend_used="onnx-fp16",
            elapsed_seconds=45.1,
            partial=True,
            remaining_files=90,
            remaining_chunks=450,
        )
        with (
            patch.object(mcp_server, "index_repository", return_value=fake_stats) as mock_idx,
            patch.object(mcp_server, "compute_coverage") as mock_cov,
        ):
            out = mcp_server.handle_tool_call("local_rag_index", {"repo_path": "C:/fake"})
            data = json.loads(out)
            self.assertTrue(data["partial"])
            self.assertEqual(data["remaining_files"], 90)
            self.assertNotIn("coverage", data)
            mock_cov.assert_not_called()
            kwargs = mock_idx.call_args.kwargs
            self.assertEqual(kwargs["embed_budget_seconds"], 45.0)
            self.assertEqual(kwargs["max_files_guard"], 5000)
            self.assertFalse(kwargs["allow_large_repo"])

    def test_local_rag_search_passes_safe_budget_and_guard(self) -> None:
        with patch.object(mcp_server, "search_repository", return_value=[]) as mock_search:
            out = mcp_server.handle_tool_call(
                "local_rag_search", {"repo_path": "C:/fake", "query": "hello"}
            )
            self.assertEqual(out, "No matching chunks found.")
            kwargs = mock_search.call_args.kwargs
            self.assertEqual(kwargs["embed_budget_seconds"], 30.0)
            self.assertEqual(kwargs["max_files_guard"], 5000)

    def test_background_warmup_runs_embedder_ensure_ready(self) -> None:
        mock_emb = MagicMock()
        with patch.object(mcp_server, "_get_cached_embedder", return_value=mock_emb):
            t = mcp_server._start_background_warmup()
            self.assertIsNotNone(t)
            t.join(timeout=2.0)
            mock_emb._ensure_ready.assert_called_once()


if __name__ == "__main__":
    unittest.main()
