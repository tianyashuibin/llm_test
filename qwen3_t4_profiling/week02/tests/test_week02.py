"""Local unit tests for week02 helpers (no GPU/torch/vllm required)."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bandwidth_model  # noqa: E402
import nsys_timeline  # noqa: E402
import profile_modules  # noqa: E402


class TestBandwidthModel(unittest.TestCase):
    def test_default_config_counts(self):
        cfg = bandwidth_model.load_config(None)
        counts = bandwidth_model.model_counts(cfg, context_len=256)
        # 28 layers * (q 2048*2048 + k 2048*1024 + v 2048*1024 + o 2048*2048
        #              + gate/up/down 3 * 2048*6144)
        per_layer = 2048 * 2048 + 2048 * 1024 + 2048 * 1024 + 2048 * 2048 + 3 * 2048 * 6144
        self.assertEqual(counts["per_layer_params"], per_layer)
        self.assertEqual(counts["linear_params"], per_layer * 28)
        self.assertEqual(counts["lm_head_params"], 151936 * 2048)
        self.assertEqual(
            counts["weight_bytes"], (counts["linear_params"] + counts["lm_head_params"]) * 2
        )
        self.assertEqual(counts["kv_cache_bytes"], 2 * 28 * 8 * 128 * 256 * 2)
        self.assertEqual(
            counts["total_dram_bytes"],
            counts["weight_bytes"]
            + counts["embed_lookup_bytes"]
            + counts["kv_cache_bytes"],
        )
        self.assertEqual(
            counts["flops_linear"], 2 * (counts["linear_params"] + counts["lm_head_params"])
        )
        self.assertEqual(counts["flops_attention"], 4 * 28 * 256 * 16 * 128)
        self.assertGreater(counts["flops"], counts["flops_linear"])

    def test_estimate_memory_bound_and_bounds(self):
        cfg = bandwidth_model.load_config(None)
        est = bandwidth_model.estimate(cfg, 256, 320.0, 65.0)
        self.assertEqual(est["bound"], "memory")
        self.assertAlmostEqual(
            est["t_memory_lower_bound_s"],
            est["total_dram_bytes"] / (320.0 * 1e9),
        )
        self.assertAlmostEqual(
            est["t_compute_lower_bound_s"], est["flops"] / (65.0 * 1e12)
        )
        self.assertEqual(est["t_lower_bound_s"], max(
            est["t_memory_lower_bound_s"], est["t_compute_lower_bound_s"]
        ))

    def test_compare_with_measurement(self):
        cfg = bandwidth_model.load_config(None)
        est = bandwidth_model.estimate(cfg, 256, 320.0, 65.0)
        est = bandwidth_model.compare_with_measurement(est, 0.02562)
        self.assertAlmostEqual(
            est["effective_bw_gbs"], est["total_dram_bytes"] / 0.02562 / 1e9
        )
        self.assertAlmostEqual(
            est["effective_bw_pct_of_peak"], est["effective_bw_gbs"] / 320.0 * 100.0
        )
        self.assertAlmostEqual(
            est["tpot_over_lower_bound"], 0.02562 / est["t_lower_bound_s"]
        )

    def test_zero_context_len_ok(self):
        cfg = bandwidth_model.load_config(None)
        counts = bandwidth_model.model_counts(cfg, 0)
        self.assertEqual(counts["kv_cache_bytes"], 0)

    def test_lm_head_bytes_and_lower_bound(self):
        cfg = bandwidth_model.load_config(None)
        est = bandwidth_model.estimate(cfg, 256, 320.0, 65.0)
        self.assertEqual(est["lm_head_bytes"], 151936 * 2048 * 2)
        self.assertAlmostEqual(
            est["lm_head_memory_lower_bound_s"], 151936 * 2048 * 2 / 320e9
        )

    def test_compare_lm_head_timing(self):
        cfg = bandwidth_model.load_config(None)
        est = bandwidth_model.estimate(cfg, 256, 320.0, 65.0)
        est = bandwidth_model.compare_with_measurement(est, 0.02562)
        timeline = {
            "by_nvtx_range": [
                {"nvtx_range": "mlp.down_proj", "count": 10, "total_ms": 50.0},
                {"nvtx_range": "lm_head", "count": 128, "total_ms": 308.0},
            ]
        }
        est = bandwidth_model.compare_lm_head_timing(est, timeline, 128)
        self.assertEqual(est["lm_head_measured_calls"], 128)
        self.assertAlmostEqual(est["lm_head_measured_total_s"], 0.308)
        self.assertAlmostEqual(est["lm_head_measured_per_token_s"], 0.308 / 128)
        self.assertAlmostEqual(
            est["lm_head_effective_bw_gbs"],
            est["lm_head_bytes"] / (0.308 / 128) / 1e9,
        )
        self.assertAlmostEqual(
            est["lm_head_over_lower_bound"],
            (0.308 / 128) / est["lm_head_memory_lower_bound_s"],
        )
        self.assertAlmostEqual(
            est["lm_head_pct_of_measured_tpot"], (0.308 / 128) / 0.02562 * 100
        )
        self.assertAlmostEqual(
            est["measured_non_lm_head_tpot_s"], 0.02562 - 0.308 / 128
        )

    def test_compare_lm_head_timing_missing_row(self):
        cfg = bandwidth_model.load_config(None)
        est = bandwidth_model.estimate(cfg, 256, 320.0, 65.0)
        est = bandwidth_model.compare_lm_head_timing(
            est, {"by_nvtx_range": []}, 128
        )
        self.assertNotIn("lm_head_measured_per_token_s", est)
        est = bandwidth_model.compare_lm_head_timing(
            est, {"by_nvtx_range": [{"nvtx_range": "lm_head", "total_ms": 1.0}]}, 0
        )
        self.assertNotIn("lm_head_measured_per_token_s", est)

    def test_arg_validation(self):
        with self.assertRaises(SystemExit):
            bandwidth_model.parse_args(["--context-len", "-1"])
        with self.assertRaises(SystemExit):
            bandwidth_model.parse_args(["--measured-tpot", "0"])
        with self.assertRaises(SystemExit):
            bandwidth_model.parse_args(["--output-tokens", "0"])

    def test_config_override(self):
        cfg = dict(bandwidth_model.DEFAULTS)
        cfg["num_hidden_layers"] = 2
        counts = bandwidth_model.model_counts(cfg, 16)
        self.assertEqual(counts["linear_params"], counts["per_layer_params"] * 2)


class TestModuleLabels(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(profile_modules.module_label("lm_head"), "lm_head")
        self.assertEqual(
            profile_modules.module_label("model.embed_tokens"), "embed_tokens"
        )
        self.assertEqual(
            profile_modules.module_label("model.layers.12.self_attn.q_proj"),
            "self_attn.q_proj",
        )
        self.assertEqual(
            profile_modules.module_label("model.layers.0.mlp.down_proj"),
            "mlp.down_proj",
        )
        self.assertEqual(profile_modules.module_label("other"), "other")


class TestNysTimeline(unittest.TestCase):
    def _make_db(self, path):
        con = sqlite3.connect(path)
        con.executescript(
            """
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, demangledName INTEGER, correlationId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                start INTEGER, end INTEGER, correlationId INTEGER, globalTid INTEGER
            );
            CREATE TABLE NVTX_EVENTS (
                start INTEGER, end INTEGER, text TEXT, globalTid INTEGER
            );
            """
        )
        con.executemany(
            "INSERT INTO StringIds VALUES (?, ?)",
            [(1, "kernel_a"), (2, "kernel_b")],
        )
        # NVTX: outer range [0, 1000], inner "self_attn.q_proj" [100, 400]
        con.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)",
            [
                (0, 1_000_000, "measured_single_request", 7),
                (100_000, 400_000, "self_attn.q_proj", 7),
            ],
        )
        # runtime launches: corr 10 at 150 (inside q_proj), corr 11 at 500 (outer only)
        con.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
            [(150_000, 160_000, 10, 7), (500_000, 510_000, 11, 7)],
        )
        # kernel_a runs [200,300] (100ns), kernel_b [520,700] (180ns), gap 220ns
        con.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
            [(200_000, 300_000, 1, 10), (520_000, 700_000, 2, 11)],
        )
        con.commit()
        con.close()

    def test_parse_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.sqlite"
            self._make_db(db)
            kernels = nsys_timeline.parse_sqlite(db)
            self.assertEqual(len(kernels), 2)
            self.assertEqual(kernels[0]["name"], "kernel_a")
            self.assertEqual(kernels[0]["nvtx_range"], "self_attn.q_proj")
            self.assertEqual(kernels[1]["nvtx_range"], "measured_single_request")
            summary = nsys_timeline.summarize(kernels)
            self.assertEqual(summary["kernel_count"], 2)
            self.assertAlmostEqual(summary["total_kernel_ms"], 0.28)
            self.assertAlmostEqual(summary["span_ms"], 0.5)
            self.assertAlmostEqual(summary["gpu_gap_ms"], 0.22)
            by_nvtx = {r["nvtx_range"]: r for r in summary["by_nvtx_range"]}
            self.assertEqual(by_nvtx["self_attn.q_proj"]["count"], 1)
            self.assertEqual(by_nvtx["measured_single_request"]["count"], 1)

    def test_write_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.sqlite"
            self._make_db(db)
            kernels = nsys_timeline.parse_sqlite(db)
            summary = nsys_timeline.summarize(kernels)
            csv_path, json_path = nsys_timeline.write_outputs(
                kernels, summary, Path(tmp) / "out"
            )
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            lines = csv_path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
