import tempfile
import unittest
from pathlib import Path

import docx
import openpyxl
import pymupdf
from PIL import Image
from pptx import Presentation

from indexer import compute_coverage, index_repository, search_repository
from mcp_server import handle_tool_call


class TestMultimodalEndToEnd(unittest.TestCase):
    def _build_mixed_repo(self, repo: Path) -> None:
        # 1. Code
        (repo / "app.py").write_text("def compute_margin(rev, cost):\n    return rev - cost\n", encoding="utf-8")

        # 2. Markdown with table + LaTeX
        (repo / "notes.md").write_text(
            "# Metrics\n\n"
            "| Quarter | Profit |\n"
            "| --- | --- |\n"
            "| Q1 | 500 |\n\n"
            "$$\n\\sigma = \\sqrt{\\frac{1}{N}\\sum x_i^2}\n$$\n",
            encoding="utf-8",
        )

        # 3. PDF
        pdf = pymupdf.open()
        p1 = pdf.new_page()
        p1.insert_text((50, 50), "Executive Summary: Cloud migration completed in Q2.")
        pdf.save(str(repo / "report.pdf"))
        pdf.close()

        # 4. DOCX
        d = docx.Document()
        d.add_paragraph("Security policy requires encrypted backups.")
        tbl = d.add_table(rows=2, cols=2)
        tbl.cell(0, 0).text = "Tier"
        tbl.cell(0, 1).text = "SLA"
        tbl.cell(1, 0).text = "Gold"
        tbl.cell(1, 1).text = "99.99%"
        d.save(str(repo / "policy.docx"))

        # 5. PPTX
        prs = Presentation()
        s1 = prs.slides.add_slide(prs.slide_layouts[1])
        s1.shapes.title.text = "Architecture"
        s1.placeholders[1].text = "Hybrid SQLite FTS5 vector retrieval."
        prs.save(str(repo / "deck.pptx"))

        # 6. XLSX
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Budget"
        ws.append(["Department", "Allocated"])
        ws.append(["AI_Research", 75000])
        wb.save(str(repo / "budget.xlsx"))
        wb.close()

        # 7. Image
        img = Image.new("RGB", (120, 80), color=(10, 180, 90))
        img.save(repo / "architecture_flow.png", format="PNG")

    def test_mixed_repo_index_coverage_and_modality_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "mixed_repo"
            repo.mkdir()
            self._build_mixed_repo(repo)
            db_path = Path(tmp) / "mixed.db"

            stats = index_repository(
                str(repo),
                backend="hash",
                custom_db_path=str(db_path),
                enable_vlm=False,
            )
            self.assertEqual(stats.total_files, 7)

            cov = compute_coverage(str(repo), custom_db_path=str(db_path))
            self.assertEqual(cov["coverage_pct"], 100.0)
            self.assertEqual(cov["eligible_files"], 7)
            self.assertEqual(cov["fully_indexed_files"], 7)
            self.assertEqual(cov["chunks_in_db"], cov["chunks_expected"])
            self.assertTrue(cov["degraded_backend"])

            # Table modality search
            table_hits = search_repository(
                str(repo),
                "AI_Research Budget",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="table",
            )
            self.assertTrue(any(h.file_path == "budget.xlsx" and h.modality == "table" for h in table_hits))

            # Equation modality search
            eq_hits = search_repository(
                str(repo),
                "sigma sqrt",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="equation",
            )
            self.assertEqual(len(eq_hits), 1)
            self.assertEqual(eq_hits[0].modality, "equation")

            # Image modality search
            img_hits = search_repository(
                str(repo),
                "architecture_flow",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="image",
            )
            self.assertEqual(len(img_hits), 1)
            self.assertEqual(img_hits[0].file_path, "architecture_flow.png")

            # PDF doc modality search
            doc_hits = search_repository(
                str(repo),
                "Cloud migration Q2",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="doc",
            )
            self.assertTrue(any(h.file_path == "report.pdf" and h.page == 1 for h in doc_hits))

    def test_mcp_search_supports_modality_filter_and_formatting(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "mcp_repo"
            repo.mkdir()
            self._build_mixed_repo(repo)
            index_repository(str(repo), backend="hash", enable_vlm=False)

            out = handle_tool_call(
                "local_rag_search",
                {"repo_path": str(repo), "query": "AI_Research Budget", "top_k": 3, "modality": "table"},
            )
            self.assertIn("budget.xlsx", out)
            self.assertIn("[table", out)


if __name__ == "__main__":
    unittest.main()
