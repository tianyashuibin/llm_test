"""Local unit tests for week01 helpers (no GPU/torch/vllm required)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import percentile, summarize  # noqa: E402
import benchmark_offline  # noqa: E402
import benchmark_online  # noqa: E402


class TestStats(unittest.TestCase):
    def test_percentile_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 95)

    def test_percentile_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            percentile([1, 2], 101)
        with self.assertRaises(ValueError):
            percentile([1, 2], -1)

    def test_percentile_single_value(self):
        self.assertEqual(percentile([5.0], 95), 5.0)

    def test_percentile_linear_interpolation(self):
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 95), 3.85)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0), 1.0)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 100), 4.0)

    def test_summarize_fields(self):
        s = summarize([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["median"], 2.5)
        self.assertAlmostEqual(s["mean"], 2.5)
        self.assertAlmostEqual(s["p95"], 3.85)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["max"], 4.0)
        self.assertGreater(s["stdev"], 0)

    def test_summarize_single_value(self):
        s = summarize([2.0])
        self.assertEqual(s["stdev"], 0.0)
        self.assertEqual(s["median"], 2.0)

    def test_summarize_empty_raises(self):
        with self.assertRaises(ValueError):
            summarize([])


class TestArgParsing(unittest.TestCase):
    def test_parse_batches(self):
        self.assertEqual(benchmark_offline.parse_batches("1,2,4"), [1, 2, 4])

    def test_parse_batches_invalid(self):
        with self.assertRaises(Exception):
            benchmark_offline.parse_batches("0")
        with self.assertRaises(Exception):
            benchmark_offline.parse_batches("x")

    def test_offline_rejects_output_over_model_len(self):
        with self.assertRaises(SystemExit):
            benchmark_offline.parse_args(
                ["--input-tokens", "1000", "--output-tokens", "100", "--max-model-len", "1024"]
            )

    def test_online_rejects_zero_concurrency(self):
        with self.assertRaises(SystemExit):
            benchmark_online.parse_args(["--concurrency", "0"])


if __name__ == "__main__":
    unittest.main()
