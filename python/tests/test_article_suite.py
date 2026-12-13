import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from stats import generate_latex_tables, run_statistical_benchmark, write_article_campaign_results


class ArticleMetricsTests(unittest.TestCase):
    def test_statistics_contain_only_published_ciphertext_metrics(self) -> None:
        image = np.arange(16, dtype=np.uint8).reshape(4, 4)
        report = run_statistical_benchmark(image, image, image.copy())

        self.assertTrue(report["round_trip"]["exact_match"])
        self.assertEqual(
            set(report["ciphertext"]),
            {"entropy", "chi2_p_value", "corr_h", "corr_v", "corr_d"},
        )
        self.assertFalse(run_statistical_benchmark(image, image, image + 1)["round_trip"]["exact_match"])

    def test_latex_export_contains_only_article_tables(self) -> None:
        segments = (
            "CA/column state",
            "block permutation",
            "CML seeds",
            "map parameters",
            "steganographic key",
        )
        campaign = {
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "build": {"executable_sha256": "hash", "precision": "float"},
            "images": [
                {
                    "image": "montage.tif",
                    "category": "set1",
                    "width": 4,
                    "height": 4,
                    "channels": 1,
                    "statistical": {
                        "round_trip": {"exact_match": True},
                        "ciphertext": {
                            "entropy": 7.9,
                            "corr_h": 0.01,
                            "corr_v": 0.02,
                            "corr_d": 0.03,
                            "chi2_p_value": 0.5,
                        },
                    },
                    "differential": {
                        "trials": 2,
                        "npcr_mean": 99.6,
                        "npcr_sd": 0.1,
                        "uaci_mean": 33.4,
                        "uaci_sd": 0.2,
                        "npcr_pass_95_count": 2,
                        "uaci_pass_95_count": 1,
                        "critical_95": {
                            "npcr_lower": 99.5,
                            "uaci_lower": 33.2,
                            "uaci_upper": 33.6,
                        },
                    },
                    "key_sensitivity": {
                        "segment_summary": {
                            name: {
                                "mean_npcr": 99.6,
                                "trials": 5,
                                "all_changed": True,
                            }
                            for name in segments
                        }
                    },
                    "performance_1x": {
                        "encrypt_internal": {"median_ms": 1.2},
                        "decrypt_internal": {"median_ms": 1.1},
                    },
                }
            ],
        }

        latex = generate_latex_tables(campaign)

        self.assertEqual(latex.count("% TABLE"), 3)
        self.assertIn("99.6000", latex)
        self.assertIn("1.200", latex)
        self.assertNotIn("NIST", latex)
        self.assertNotIn("LSE", latex)
        self.assertNotIn("throughput", latex)

        with tempfile.TemporaryDirectory() as output_dir, redirect_stdout(io.StringIO()):
            artifacts = write_article_campaign_results(campaign, output_dir)
            self.assertEqual(
                set(artifacts),
                {"json", "summary_csv", "key_sensitivity_csv", "latex"},
            )
            with Path(artifacts["summary_csv"]).open(newline="", encoding="utf-8") as stream:
                fields = next(csv.reader(stream))
            self.assertIn("cipher_entropy", fields)
            self.assertIn("npcr_95_lower", fields)
            self.assertNotIn("lse_mean", fields)


if __name__ == "__main__":
    unittest.main()
