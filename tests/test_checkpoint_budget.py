import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from indexer import _is_protected_os_root, index_repository


class TestCheckpointBudgetAndGuard(unittest.TestCase):
    def _create_sample_repo(self, root: Path, num_files: int = 6) -> None:
        for i in range(num_files):
            (root / f"mod_{i}.py").write_text(
                f"def func_{i}(x):\n    '''Helper function {i}.'''\n    return x + {i}\n",
                encoding="utf-8",
            )

    def test_protected_os_root_detection(self) -> None:
        self.assertTrue(_is_protected_os_root(Path("C:/")))
        self.assertTrue(_is_protected_os_root(Path("C:/Windows")))
        self.assertTrue(_is_protected_os_root(Path("C:/Users")))
        self.assertFalse(_is_protected_os_root(Path("C:/AI/LocalRAG")))

    def test_max_files_guard_blocks_until_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "big_repo"
            repo.mkdir()
            db_path = Path(tmp) / "cache.db"
            self._create_sample_repo(repo, num_files=6)

            stats_blocked = index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
                max_files_guard=3,
                allow_large_repo=False,
            )
            self.assertIsNotNone(stats_blocked.guard_triggered)
            self.assertTrue(stats_blocked.partial)
            self.assertEqual(stats_blocked.new_chunks_embedded, 0)
            self.assertEqual(stats_blocked.remaining_files, 6)

            stats_allowed = index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
                max_files_guard=3,
                allow_large_repo=True,
            )
            self.assertIsNone(stats_allowed.guard_triggered)
            self.assertFalse(stats_allowed.partial)
            self.assertEqual(stats_allowed.total_files, 6)
            self.assertEqual(stats_allowed.remaining_files, 0)

    def test_checkpointed_embed_budget_saves_progress_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "resume_repo"
            repo.mkdir()
            db_path = Path(tmp) / "cache.db"
            self._create_sample_repo(repo, num_files=6)

            call_counts = {"batches": 0, "texts": 0}

            def slow_encode(self_emb, texts, batch_size=16):
                call_counts["batches"] += 1
                call_counts["texts"] += len(texts)
                time.sleep(0.06)
                self_emb.active_backend = "lexical-hash (offline fallback)"
                vecs = np.ones((len(texts), 768), dtype=np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                return vecs

            with patch("indexer.JinaCodeEmbedder.encode", new=slow_encode):
                # Tight budget: allows first batch (~2 files), then stops cleanly
                first = index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=False,
                    embed_budget_seconds=0.04,
                    checkpoint_chunk_batch=2,
                )
                self.assertTrue(first.partial)
                self.assertGreater(first.indexed_files, 0)
                self.assertLess(first.indexed_files, 6)
                self.assertEqual(first.indexed_files + first.remaining_files, 6)
                self.assertEqual(first.total_files, first.indexed_files)
                first_embedded = first.new_chunks_embedded

                # Second call without budget resumes ONLY remaining files
                second = index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=False,
                    embed_budget_seconds=None,
                    checkpoint_chunk_batch=2,
                )
                self.assertFalse(second.partial)
                self.assertEqual(second.remaining_files, 0)
                self.assertEqual(second.remaining_chunks, 0)
                self.assertEqual(second.total_files, 6)
                self.assertEqual(second.indexed_files, 6 - first.indexed_files)
                self.assertEqual(call_counts["texts"], first_embedded + second.new_chunks_embedded)


if __name__ == "__main__":
    unittest.main()
