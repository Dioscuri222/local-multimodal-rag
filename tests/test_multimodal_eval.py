import json
import tempfile
import unittest
from pathlib import Path

import docx
import openpyxl
import pymupdf
from PIL import Image

from evaluator import evaluate_repository
from indexer import _source_priority_adjustment


class TestMultimodalEvalAndRanking(unittest.TestCase):
    def test_source_priority_adjustment_prefers_impl_over_readme_and_tests(self):
        # Implementation vs README/tests on code query
        self.assertEqual(_source_priority_adjustment("typer command delete cache", "cli.py", "code"), 0.0)
        self.assertLess(_source_priority_adjustment("typer command delete cache", "README.md", "code"), 0.0)
        self.assertLess(_source_priority_adjustment("typer command delete cache", "tests/test_cli.py", "code"), 0.0)

        # No penalty when query explicitly mentions readme/test or when chunk is non-code multimodal
        self.assertEqual(_source_priority_adjustment("update readme badges", "README.md", "code"), 0.0)
        self.assertEqual(_source_priority_adjustment("unit test for scanner", "tests/test_scanner.py", "code"), 0.0)
        self.assertEqual(_source_priority_adjustment("revenue table", "report.pdf", "table"), 0.0)
        self.assertEqual(_source_priority_adjustment("architecture diagram", "README.md", "image"), 0.0)

    def test_multimodal_golden_eval_measures_pdf_office_table_equation_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "mm_eval_repo"
            repo.mkdir()

            (repo / "billing.py").write_text(
                "def calculate_invoice_total(subtotal, tax_rate):\n    return subtotal * (1 + tax_rate)\n",
                encoding="utf-8",
            )
            (repo / "formulas.md").write_text(
                "# Physics\n\n"
                "| Constant | Value |\n"
                "| --- | --- |\n"
                "| Planck | 6.626e-34 |\n\n"
                "$$\nE = h \\nu\n$$\n",
                encoding="utf-8",
            )

            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_text((50, 50), "Kubernetes Deployment Runbook: Zero-downtime rolling upgrades.")
            pdf.save(str(repo / "runbook.pdf"))
            pdf.close()

            d = docx.Document()
            d.add_paragraph("Incident Escalation Matrix for PagerDuty on-call engineers.")
            d.save(str(repo / "incident.docx"))

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Latency"
            ws.append(["Service", "P99_ms"])
            ws.append(["PaymentGateway", 42])
            wb.save(str(repo / "latency.xlsx"))
            wb.close()

            Image.new("RGB", (100, 100), color=(0, 128, 255)).save(repo / "topology_diagram.png", format="PNG")

            eval_path = Path(tmp) / "mm_eval.json"
            eval_path.write_text(
                json.dumps(
                    {
                        "cases": [
                            {"id": "code", "query": "calculate_invoice_total subtotal tax_rate", "expected": [{"file": "billing.py"}]},
                            {"id": "pdf", "query": "Kubernetes Deployment Runbook rolling upgrades", "expected": [{"file": "runbook.pdf"}]},
                            {"id": "docx", "query": "Incident Escalation Matrix PagerDuty", "expected": [{"file": "incident.docx"}]},
                            {"id": "xlsx", "query": "PaymentGateway P99_ms Latency", "expected": [{"file": "latency.xlsx"}]},
                            {"id": "table", "query": "Planck 6.626e-34 Constant", "expected": [{"file": "formulas.md"}]},
                            {"id": "image", "query": "topology_diagram", "expected": [{"file": "topology_diagram.png"}]},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            res = evaluate_repository(str(repo), eval_file=str(eval_path), top_k=3, backend="hash")
            self.assertEqual(res["status"], "MEASURED")
            self.assertEqual(res["cases"], 6)
            self.assertEqual(res["metrics"]["recall@3"]["pct"], 100.0)
            self.assertGreaterEqual(res["mrr"], 0.8)


if __name__ == "__main__":
    unittest.main()
