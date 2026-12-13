import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mcp_server


class TestMcpAntiTimeout(unittest.TestCase):
    def test_mcp_index_defaults_to_enable_vlm_false_and_45s_budget(self):
        fake_stats = SimpleNamespace(repo_root="/repo", total_files=1)
        with (
            patch("mcp_server.index_repository", return_value=fake_stats) as mock_idx,
            patch("mcp_server.compute_coverage", return_value={"verdict": "COMPLETE"}),
        ):
            out = mcp_server.handle_tool_call("local_rag_index", {"repo_path": "/repo"})

        self.assertIn("COMPLETE", out)
        self.assertFalse(mock_idx.call_args.kwargs["enable_vlm"])
        self.assertEqual(mock_idx.call_args.kwargs["vlm_budget_seconds"], 45.0)

    def test_mcp_index_allows_explicit_enable_vlm_true(self):
        fake_stats = SimpleNamespace(repo_root="/repo", total_files=1)
        with (
            patch("mcp_server.index_repository", return_value=fake_stats) as mock_idx,
            patch("mcp_server.compute_coverage", return_value={"verdict": "COMPLETE"}),
        ):
            mcp_server.handle_tool_call("local_rag_index", {"repo_path": "/repo", "enable_vlm": True})

        self.assertTrue(mock_idx.call_args.kwargs["enable_vlm"])
        self.assertEqual(mock_idx.call_args.kwargs["vlm_budget_seconds"], 45.0)

    def test_mcp_search_passes_enable_vlm_false(self):
        with patch("mcp_server.search_repository", return_value=[]) as mock_search:
            mcp_server.handle_tool_call("local_rag_search", {"repo_path": "/repo", "query": "SRS"})

        self.assertFalse(mock_search.call_args.kwargs["enable_vlm"])


if __name__ == "__main__":
    unittest.main()
