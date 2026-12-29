"""Small hand-calculated panels, independent of the simulator and model."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments.robot_preview.analysis import analyze_paired_results, write_report
from experiments.robot_preview.config import GROUPS


def row(episode, condition, success=True, **changes):
    group = GROUPS[condition]
    ids = changes.get("selected_indices", [] if condition == "NoHistory" else [0, 2])
    return dict({
        "experiment_id": "test", "task": "task", "model": "model", "checkpoint": "weights",
        "model_seed": 7, "selection_seed": 9, "source": "synthetic",
        "preview_method": "visibility", "preview_size": 64, "threshold": 0.1,
        "episode_id": str(episode), "condition": condition,
        "history_digest": f"history-{episode}", "history_length": 5,
        "sampling_mode": group.mode, "preview_delay": group.delay,
        "candidate_capacity": group.capacity, "selected_indices": ids,
        "history_budget": len(ids or ()), "effective_history_tokens": 32 * len(ids or ()),
        "execution_status": "completed", "task_success": success,
        "first_target_correct": None, "evidence_covered": None,
        "episode_steps": None, "inference_latency_ms": None, "gpu_peak_memory_mb": None,
    }, **changes)


def panel(episode, names, scores):
    return [row(episode, name, bool(int(score))) for name, score in zip(names, scores, strict=True)]


class PairedAnalysisTests(unittest.TestCase):
    def test_pilot_contrast_signs(self):
        records = panel(1, "BEFGIK", "010001")
        report = analyze_paired_results(records)
        expected = {"E-F": 100, "F-G": 0, "E-G": 100, "I-E": -100, "K-G": 100,
                    "D": -100, "I": 200}
        actual = {k: v["task_success"]["estimate_pp"] for k, v in report["contrasts"].items()}
        self.assertEqual(actual, expected)
        self.assertEqual(report["contrasts"]["I"]["task_success"]["ci95_pp"], [-200, 200])
        self.assertEqual(report, analyze_paired_results(records[::-1]))
        self.assertEqual(len(report["pairs"]), 15)

    def test_complete_cases_are_metric_and_contrast_specific(self):
        records = (panel(1, "EFGIK", "10001") + panel(2, "EFGI", "0101")
                   + panel(3, "EGK", "010") + panel(4, "EFIK", "1111"))
        for r in records:
            r["evidence_covered"] = r["condition"] == "F"
            if r["episode_id"] == "1" and r["condition"] == "F":
                r.update(execution_status="timeout", task_success=None,
                         effective_history_tokens=None)
        report = analyze_paired_results(records)
        d = report["contrasts"]["D"]
        self.assertEqual(d["n_shared"], 2)
        self.assertEqual(d["task_success"]["n"], 1)
        self.assertEqual(d["task_success"]["estimate_pp"], 200)
        self.assertEqual(d["evidence_covered"]["n"], 2)
        self.assertEqual(d["first_target_correct"]["n"], 0)
        self.assertIsNone(d["first_target_correct"]["estimate_pp"])
        interaction = report["contrasts"]["I"]["task_success"]
        self.assertEqual((interaction["n"], interaction["estimate_pp"]), (1, 200))
        self.assertEqual(report["conditions"]["G"]["missing"], 1)
        self.assertEqual(report["pairs"]["E-G"]["task_success"]["n"], 3)

    def test_wins_losses_ties_and_no_imputation(self):
        records = [r for i, scores in enumerate(["10", "01", "00", "11", "10"])
                   for r in panel(i, "EF", scores)]
        for i, status in enumerate(("timeout", "error", "skipped", "completed"), start=5):
            records.extend([row(i, "E", False),
                            row(i, "F", None, execution_status=status, episode_steps=999
                                if status != "completed" else None)])
        records[1]["episode_steps"] = 0
        records[3]["episode_steps"] = 20
        report = analyze_paired_results(records)
        f = report["conditions"]["F"]
        self.assertEqual(f["execution_status"],
                         {"completed": 6, "timeout": 1, "error": 1, "skipped": 1})
        self.assertEqual(f["episode_steps"]["mean"], 10)
        self.assertEqual(f["task_success"], {"n": 5, "positive": 2, "negative": 3, "rate": 0.4})
        pair = report["pairs"]["E-F"]
        self.assertEqual(pair["n_shared"], 9)
        scores = pair["task_success"]
        self.assertEqual((scores["n"], scores["wins"], scores["losses"], scores["ties"]),
                         (5, 2, 1, 2))
        self.assertEqual((scores["both_success"], scores["both_failure"]), (1, 1))
        self.assertEqual(scores["estimate_pp"], 20)

    def test_hoeffding_interval_is_on_the_paired_score(self):
        records = [r for i in range(100) for r in panel(i, "EF", "10")]
        score = analyze_paired_results(records)["pairs"]["E-F"]["task_success"]
        lo, hi = score["ci95_pp"]
        self.assertAlmostEqual(lo, 100 - 200 * math.sqrt(math.log(40) / 200))
        self.assertEqual(hi, 100)

    def test_offline_reports_selection_and_evidence_only(self):
        records = [row(i, name, None, source="offline", execution_status="skipped",
                       effective_history_tokens=None, evidence_covered=name == "E",
                       evidence_recall=i / 2 if name == "E" else 0,
                       selected_indices=[1, 2] if i == 1 and name == "F" else [0, 2])
                   for i in (1, 2) for name in "EF"]
        with tempfile.TemporaryDirectory() as tmp:
            report = write_report(records, Path(tmp))
            html = (Path(tmp) / "report.html").read_text(encoding="utf-8")
        pair = report["pairs"]["E-F"]
        self.assertEqual(pair["selection"]["same_rate"], 0.5)
        self.assertAlmostEqual(pair["selection"]["mean_jaccard"], 2 / 3)
        self.assertIsNone(pair["task_success"]["ci95_pp"])
        self.assertEqual(pair["evidence_covered"]["estimate_pp"], 100)
        self.assertIsNone(report["conditions"]["E"]["task_success"]["rate"])
        self.assertEqual(report["conditions"]["F"]["evidence_covered"]["rate"], 0)
        self.assertEqual(report["conditions"]["E"]["evidence_recall"]["mean"], 0.75)
        self.assertIn("75.0% (n=2)", html)
        self.assertIn("No task success rate was measured", html)
        self.assertIn("effective_history_tokens unobserved", html)
        self.assertNotIn('aria-label="Task success', html)
        self.assertIn('aria-label="Evidence covered', html)

    def test_diagnostic_budgets_may_vary_by_episode(self):
        records = [row(i, c, c == "Full", selected_indices=ids if c != "NoHistory" else [])
                   for i, ids in enumerate(([2], [0, 1, 2, 3]))
                   for c in ("Full", "NoHistory", "EvidenceRemoved")]
        report = analyze_paired_results(records)
        self.assertEqual(report["curves"], {})
        self.assertEqual(report["pairs"]["Full-NoHistory"]["selection"]["same_rate"], 0)
        self.assertEqual(report["contrasts"]["Full-EvidenceRemoved"]["task_success"]["n"], 2)
        records[2] = row(0, "EvidenceRemoved", selected_indices=[1, 2])
        with self.assertRaisesRegex(ValueError, "history_budget"):
            analyze_paired_results(records)

    def test_official_indices_unobserved(self):
        records = [row(1, "A", selected_indices=None, evidence_covered=False),
                   row(1, "B"), row(2, "A", selected_indices=[1]), row(2, "B")]
        report = analyze_paired_results(records)
        self.assertEqual(report["pairs"]["A-B"]["selection"]["n"], 1)
        self.assertEqual(report["pairs"]["A-B"]["task_success"]["n"], 2)
        self.assertEqual(report["conditions"]["A"]["history_budget"]["n"], 1)
        self.assertIsNone(report["conditions"]["A"]["evidence_covered"]["rate"])

    def test_invalid_panels(self):
        first = row(1, "E")
        for bad in (first, row(1, "Full"), row(1, "B", selected_indices=[0]),
                    row(2, "B", selected_indices=[0]), row(1, "B", selected_indices=[0, 0]),
                    row(1, "F", history_length=10), row(1, "F", history_digest="other"),
                    row(1, "F", effective_history_tokens=32), row(1, "F", preview_delay=2),
                    row(1, "F", candidate_capacity=2), row(1, "F", first_target_correct=1),
                    row(1, "F", inference_latency_ms=math.nan)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_paired_results([first, bad])
        for key in ("experiment_id", "task", "model", "model_seed", "source", "checkpoint",
                    "preview_size", "preview_method", "threshold", "selection_seed", "run_config"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                analyze_paired_results([first, row(1, "F", **{key: "other"})])
        with self.assertRaises(ValueError):
            analyze_paired_results([])

    def test_full_report_safe_and_reproducible(self):
        records = panel(1, "ABCDEFGHIJKL", "111100001111")
        for r in records:
            r["experiment_id"] = "<script>alert(1)</script>"
            r["checkpoint"] = '"><img src=x>'
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "analysis"
            report = write_report(records, out)
            self.assertEqual(json.loads((out / "summary.json").read_text(encoding="utf-8")), report)
            html = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("Synthetic validation only", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("d=4", html)
        self.assertNotIn("L316 ", html)
        self.assertEqual([p["delay"] for p in report["curves"]["1"]], [0, 1, 2, 4])
        self.assertEqual([p["condition"] for p in report["curves"]["2"]], list("IJKL"))
