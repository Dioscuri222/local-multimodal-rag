import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

from indexer import index_repository
from scanner import DEFAULT_IGNORE_DIRS, scan_repository


class TestFastScanSkipAndIgnore(unittest.TestCase):
    def _create_pdf(self, path: Path, text: str) -> None:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), text)
        doc.save(str(path))
        doc.close()

    def test_conda_and_installer_dirs_are_ignored(self) -> None:
        for d in ("conda", "miniconda3", "anaconda3", ".conda", "installer_files"):
            self.assertIn(d, DEFAULT_IGNORE_DIRS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
            for ignored in ("conda", "installer_files"):
                sub = root / ignored / "lib"
                sub.mkdir(parents=True)
                (sub / "junk.py").write_text("x = 1\n", encoding="utf-8")

            res = scan_repository(str(root))
            rels = [f.rel_path for f in res.files]
            self.assertEqual(rels, ["app.py"])

    def test_unchanged_pdf_and_code_skip_parsing_on_rescan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "nongit_docs"
            repo.mkdir()
            db_path = Path(tmp) / "cache.db"

            pdf_path = repo / "spec.pdf"
            self._create_pdf(pdf_path, "System Architecture Specification v1")
            py_path = repo / "main.py"
            py_path.write_text("def compute_value(x):\n    return x * 2\n", encoding="utf-8")

            # First index: parses both files
            s1 = index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
            )
            self.assertEqual(s1.indexed_files, 2)
            self.assertGreater(s1.total_chunks, 0)

            # Second index (no changes): must NOT re-parse PDF or re-chunk Python file
            with (
                patch("multimodal.parse_pdf_file", side_effect=AssertionError("PDF should not be re-parsed!")) as mock_pdf,
                patch("scanner.chunk_file_content", side_effect=AssertionError("Code should not be re-chunked!")) as mock_chunk,
            ):
                s2 = index_repository(
                    str(repo),
                    backend="hash",
                    custom_db_path=str(db_path),
                    enable_vlm=False,
                )
                self.assertEqual(s2.indexed_files, 0)
                self.assertEqual(s2.skipped_unchanged_files, 2)
                self.assertEqual(s2.total_files, 2)
                mock_pdf.assert_not_called()
                mock_chunk.assert_not_called()

            # Modify PDF: MUST re-parse and update chunks!
            self._create_pdf(pdf_path, "System Architecture Specification v2 UPDATED")
            s3 = index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
            )
            self.assertEqual(s3.indexed_files, 1)
            self.assertEqual(s3.total_files, 2)


if __name__ == "__main__":
    unittest.main()
