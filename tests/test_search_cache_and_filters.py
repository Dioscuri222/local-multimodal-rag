import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mcp_server
from indexer import (
    _VECTOR_CACHE,
    _build_fts5_query,
    index_repository,
    search_repository,
)


class TestSearchCacheAndFilters(unittest.TestCase):
    def test_fts5_query_expands_camelcase_and_snakecase(self) -> None:
        q = _build_fts5_query("parsePdfDocument embed_budget_seconds")
        self.assertIn('"parsePdfDocument"', q)
        self.assertIn('"parse"', q)
        self.assertIn('"Pdf"', q)
        self.assertIn('"Document"', q)
        self.assertIn('"embed_budget_seconds"', q)
        self.assertIn('"embed"', q)
        self.assertIn('"budget"', q)
        self.assertIn('"seconds"', q)

    def test_vector_cache_populates_and_invalidates_on_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "cache_repo"
            (repo / "api").mkdir(parents=True)
            (repo / "ui").mkdir(parents=True)
            db_path = Path(tmp) / "cache.db"

            (repo / "api" / "auth.py").write_text(
                "def verifyJwtToken(token):\n    return token.startswith('Bearer ')\n",
                encoding="utf-8",
            )
            (repo / "ui" / "login.py").write_text(
                "def renderLoginButton():\n    return '<button>Login</button>'\n",
                encoding="utf-8",
            )

            index_repository(str(repo), backend="hash", custom_db_path=str(db_path), enable_vlm=False)
            _VECTOR_CACHE.clear()

            # First search populates vector cache
            hits1 = search_repository(
                str(repo),
                query="verify jwt token",
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
            )
            self.assertGreater(len(hits1), 0)
            self.assertIn(str(db_path.resolve()), _VECTOR_CACHE)

            # Scoped path_prefix search restricts results to ui/ only
            ui_hits = search_repository(
                str(repo),
                query="login token",
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                path_prefix="ui",
            )
            self.assertGreater(len(ui_hits), 0)
            self.assertTrue(all(h.file_path.startswith("ui/") for h in ui_hits))

            # Add a new file & re-index -> cache must invalidate and return new file immediately
            (repo / "api" / "billing.py").write_text(
                "def chargeInvoiceStripe(amount):\n    return amount * 100\n",
                encoding="utf-8",
            )
            index_repository(str(repo), backend="hash", custom_db_path=str(db_path), enable_vlm=False)
            hits2 = search_repository(
                str(repo),
                query="chargeInvoiceStripe",
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
            )
            self.assertTrue(any(h.file_path == "api/billing.py" for h in hits2))

    def test_mcp_missing_required_arg_raises_clean_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            mcp_server.handle_tool_call("local_rag_search", {"query": "hello"})
        self.assertIn("repo_path", str(ctx.exception))

    def test_mcp_search_forwards_path_prefix_and_auto_index(self) -> None:
        with patch.object(mcp_server, "search_repository", return_value=[]) as mock_s:
            mcp_server.handle_tool_call(
                "local_rag_search",
                {
                    "repo_path": "C:/fake",
                    "query": "auth",
                    "path_prefix": "src/api",
                    "auto_index": False,
                },
            )
            kwargs = mock_s.call_args.kwargs
            self.assertEqual(kwargs["path_prefix"], "src/api")
            self.assertFalse(kwargs["auto_index"])


if __name__ == "__main__":
    unittest.main()
