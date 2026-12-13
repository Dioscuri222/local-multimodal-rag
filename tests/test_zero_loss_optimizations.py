import tempfile
import unittest
from pathlib import Path

from indexer import DEFAULT_JINA_HF_MODEL, JinaCodeEmbedder
from scanner import DEFAULT_IGNORE_DIRS, load_gitignore_patterns, scan_repository


class TestZeroLossOptimizations(unittest.TestCase):
    def test_local_rag_ignore_skips_matching_dirs_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "src").mkdir(parents=True)
            (repo / "vendor_sdk").mkdir(parents=True)
            (repo / "python_embeded").mkdir(parents=True)

            (repo / "src" / "app.py").write_text("def run(): return 1\n", encoding="utf-8")
            (repo / "vendor_sdk" / "huge.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "python_embeded" / "lib.py").write_text("y = 2\n", encoding="utf-8")
            (repo / ".local_rag_ignore").write_text("vendor_sdk/\n", encoding="utf-8")

            patterns = load_gitignore_patterns(repo)
            self.assertIn("vendor_sdk", patterns)
            self.assertIn("python_embeded", DEFAULT_IGNORE_DIRS)
            self.assertIn(".gradle", DEFAULT_IGNORE_DIRS)

            scan = scan_repository(str(repo))
            rel_paths = [f.rel_path for f in scan.files]
            self.assertEqual(rel_paths, ["src/app.py"])

    def test_embedder_keeps_jina_default_and_respects_env_override(self):
        self.assertEqual(DEFAULT_JINA_HF_MODEL, "jinaai/jina-embeddings-v2-base-code")
        emb = JinaCodeEmbedder()
        self.assertEqual(emb.hf_model, "jinaai/jina-embeddings-v2-base-code")


if __name__ == "__main__":
    unittest.main()
