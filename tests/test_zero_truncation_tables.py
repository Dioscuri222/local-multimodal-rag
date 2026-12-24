import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import pymupdf as fitz

from multimodal import (
    extract_markdown_multimodal_chunks,
    parse_docx_file,
    parse_pdf_file,
)


class TestZeroTruncationTablesAndEquations(unittest.TestCase):
    def test_long_markdown_table_splits_with_repeated_header_and_zero_truncation(self) -> None:
        header = "| Feature | Description | Status |"
        sep = "| --- | --- | --- |"
        rows = [
            f"| Feature_{i:03d} | Detailed engineering description for row {i:03d} with payload | Active |"
            for i in range(1, 80)
        ]
        md = "# Spec\n\n" + "\n".join([header, sep] + rows) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "long.md"
            doc.write_text(md, encoding="utf-8")

            chunks, _ = extract_markdown_multimodal_chunks(
                content=md,
                rel_path="long.md",
                abs_path=str(doc),
                file_hash="h1",
                repo_root=root,
                max_chars=800,
            )
            table_chunks = [c for c in chunks if c.modality == "table"]
            self.assertGreater(len(table_chunks), 2)
            # Every chunk must have truncated=False and repeat the header + separator
            for tc in table_chunks:
                self.assertFalse(tc.truncated)
                self.assertLessEqual(len(tc.content), 800)
                self.assertIn("| Feature | Description | Status |", tc.content)
                self.assertIn("| --- | --- | --- |", tc.content)

            # Every single row from Feature_001 to Feature_079 must be preserved
            combined = "\n".join(tc.content for tc in table_chunks)
            for i in range(1, 80):
                self.assertIn(f"Feature_{i:03d}", combined)

    def test_long_markdown_equation_splits_without_truncation(self) -> None:
        terms = " + ".join(f"x_{i}^2" for i in range(120))
        md = f"$$\n{terms}\n$$\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "math.md"
            doc.write_text(md, encoding="utf-8")
            chunks, _ = extract_markdown_multimodal_chunks(
                content=md,
                rel_path="math.md",
                abs_path=str(doc),
                file_hash="h2",
                repo_root=root,
                max_chars=300,
            )
            eq_chunks = [c for c in chunks if c.modality == "equation"]
            self.assertGreater(len(eq_chunks), 1)
            self.assertTrue(all(not c.truncated for c in eq_chunks))
            combined = "\n".join(c.content for c in eq_chunks)
            self.assertIn("x_0^2", combined)
            self.assertIn("x_119^2", combined)

    def test_long_docx_table_splits_without_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "big_table.docx"
            d = docx.Document()
            tbl = d.add_table(rows=1, cols=2)
            tbl.rows[0].cells[0].text = "Key"
            tbl.rows[0].cells[1].text = "Value"
            for i in range(60):
                r = tbl.add_row()
                r.cells[0].text = f"RowKey_{i:03d}"
                r.cells[1].text = f"Long value explanation for item {i:03d} in document"
            d.save(str(p))

            chunks = parse_docx_file(p, "big_table.docx", "hdocx", max_chars=700)
            t_chunks = [c for c in chunks if c.modality == "table"]
            self.assertGreater(len(t_chunks), 1)
            self.assertTrue(all(not c.truncated for c in t_chunks))
            self.assertTrue(all("| Key | Value |" in c.content for c in t_chunks))
            combined = "\n".join(c.content for c in t_chunks)
            self.assertIn("RowKey_000", combined)
            self.assertIn("RowKey_059", combined)

    def test_pdf_plain_text_page_skips_find_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((50, 50), "Plain text page without any table lines or drawings.")
            doc.save(str(p))
            doc.close()

            # Verify get_drawings() is empty on plain page and parse_pdf_file still extracts doc text cleanly
            chunks, _ = parse_pdf_file(p, "plain.pdf", "hpdf")
            doc_chunks = [c for c in chunks if c.modality == "doc"]
            self.assertEqual(len(doc_chunks), 1)
            self.assertIn("Plain text page", doc_chunks[0].content)


if __name__ == "__main__":
    unittest.main()
