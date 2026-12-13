import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import indexer
import mcp_server


class TestWarmEmbedderCache(unittest.TestCase):
    def tearDown(self):
        indexer.unload_cached_embedder()

    def test_keep_embedder_warm_reuses_cached_embedder_without_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            db_path = Path(tmp) / "warm.db"

            indexer.unload_cached_embedder()
            indexer.index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
                keep_embedder_warm=True,
            )
            self.assertIn("hash", indexer._EMBEDDER_CACHE)
            self.assertIsNotNone(indexer._EMBEDDER_CACHE["hash"].active_backend)

    def test_mcp_index_passes_keep_embedder_warm_true(self):
        from types import SimpleNamespace

        fake_stats = SimpleNamespace(repo_root="/repo", total_files=1)
        with (
            patch("mcp_server.index_repository", return_value=fake_stats) as mock_idx,
            patch("mcp_server.compute_coverage", return_value={"verdict": "COMPLETE"}),
        ):
            mcp_server.handle_tool_call("local_rag_index", {"repo_path": "/repo"})

        self.assertTrue(mock_idx.call_args.kwargs["keep_embedder_warm"])


if __name__ == "__main__":
    unittest.main()
