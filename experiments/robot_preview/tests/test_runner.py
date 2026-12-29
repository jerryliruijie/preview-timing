"""Integration tests exercise the boundary without installing any robot package."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.robot_preview.adapters import History, HistoryUse, InferenceError, Outcome, SimulationError
from experiments.robot_preview.analysis import analyze_paired_results
from experiments.robot_preview.adapters.fixtures import FixtureAdapter, fixture, read_npz
from experiments.robot_preview.adapters.robomme import export_npz, from_pre_traj, gather_indices
from experiments.robot_preview.config import Config, load_config
from experiments.robot_preview.records import AuditError, read_records
from experiments.robot_preview.runner import analyze_run, run_offline, run_panel, run_synthetic
from experiments.robot_preview.selection import diagnostic_replacement, plan


class SpyAdapter:
    """An adapter double. Rows are only ever written inside a temp directory."""
    model = "adapter-double"
    checkpoint = "test-only"

    def __init__(self, fault=None):
        self.fault = fault
        self.events = []
        self.generation = 0
        self.directories = set()

    def load_policy(self):
        self.events.append("load")

    def reset_policy_memory(self, *, seed):
        self.events.append(("clear", seed))
        self.generation += 1
        self.selection = None

    def reset_episode(self, task, episode_id, *, output_dir):
        self.events.append("reset")
        self.directories.add(output_dir)
        self.history = fixture(episode_id)[0]
        self.history = replace(self.history, initial_observation_digest="a" * 64)
        if self.generation == 2:
            if self.fault == "changed_rgb":
                self.history.images[-1, 0, 0] ^= 1
            if self.fault == "changed_aux":
                self.history.aligned["timestamps"][0] += 1
            if self.fault == "changed_initial":
                self.history = replace(self.history, initial_observation_digest="b" * 64)

    def get_initial_observations(self):
        self.events.append("read")
        return self.history

    def set_history_indices(self, selected):
        self.events.append("install")
        self.selection = selected
        if np.shares_memory(selected.images, self.history.images):
            raise AssertionError("Prefix leaked through a slice")
        if selected.images.base is not None:
            raise AssertionError("Backing array reachable")
        np.testing.assert_array_equal(selected.aligned["timestamps"], selected.indices)
        np.testing.assert_array_equal(selected.images, self.history.images[list(selected.indices)])

    def execute_episode(self):
        self.events.append("execute")
        if self.generation == 1:
            if self.fault == "timeout":
                raise TimeoutError()
            if self.fault == "failed_model":
                raise InferenceError()
            if self.fault == "failed_env":
                raise SimulationError()
            if self.fault == "capacity":
                gather_indices(self.selection, step_idx=90, total_slots=8, prefix_slots=8)
        ids = self.selection.indices if self.selection is not None else self.history.default_indices
        tokens = len(ids) * 16
        if self.fault == "unequal" and self.generation == 2:
            tokens += 1
        first = HistoryUse(ids, tokens)
        second = first
        if self.fault == "late_leak":
            second = HistoryUse((0,), 16)
        if self.fault == "token_change":
            second = HistoryUse(ids, tokens + 1)
        return Outcome(False, (first, second), first_target_correct=True, episode_steps=17)


class TestRunner(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "trial"
        self.cfg = load_config("pilot")

    def test_all_profiles(self):
        for name, n in (("baseline", 1), ("diagnostic", 3), ("pilot", 6), ("full", 12)):
            folder = self.tmp / name
            summary = run_synthetic(load_config(name), 3, folder)
            self.assertEqual(summary["n_records"], n * 3)
            self.assertEqual(summary["config"]["source"], "synthetic")
            self.assertTrue((folder / "report.html").is_file())
            self.assertEqual(analyze_run(folder), summary)
            if name == "full":
                self.assertEqual(summary["pairs"]["I-E"]["selection"]["same"], 3)
                self.assertEqual(summary["contrasts"]["I"]["task_success"]["n"], 3)
            if name == "diagnostic":
                self.assertEqual(summary["conditions"]["NoHistory"]["task_success"]["rate"], 0)
                self.assertEqual(summary["conditions"]["EvidenceRemoved"]["evidence_covered"]["rate"], 0)
                self.assertEqual(summary["conditions"]["Full"]["evidence_covered"]["rate"], 1)

    def test_reproducibility_and_no_overwrites(self):
        cfg = replace(load_config("full"), preview_method="difference")
        other = self.tmp / "trial2"
        for dest in (self.out, other):
            run_synthetic(cfg, 2, dest)
        for filename in ("episodes.jsonl", "summary.json", "report.html", "equal_inputs.json"):
            self.assertEqual((self.out / filename).read_bytes(), (other / filename).read_bytes())
        with self.assertRaises(FileExistsError):
            run_synthetic(cfg, 1, self.out)
        with self.assertRaises(ValueError):
            run_panel(FixtureAdapter(), cfg, ["0"], self.tmp / "invalid")

    def test_all_low_control_can_still_change_with_delay(self):
        np.savez(self.tmp / "flat.npz", images=np.zeros((10, 2, 2, 3), dtype=np.uint8))
        cfg = replace(load_config("full"), history_budget=1)
        summary = run_offline(cfg, self.tmp, self.out)
        checks = summary["timing_checks"]
        self.assertEqual(len(checks["all_low"]), 8)
        for r in checks["all_low"].values():
            self.assertEqual(r, {"n": 1, "any_high_score": 0, "same_as_all_low": 1})
        self.assertTrue(any("all-low" in w for w in summary["warnings"]))
        self.assertEqual(summary["pairs"]["E-F"]["selection"]["same"], 0)
        self.assertEqual(checks["equal_input_checks"]["J-F"]["paired_outcomes"], 0)

    def test_same_input_disagreement_is_flagged_and_not_reused(self):
        run_synthetic(load_config("full"), 2, self.out)
        rows = read_records(self.out / "episodes.jsonl")
        row = next(r for r in rows if r["condition"] == "I")
        row["task_success"] = not row["task_success"]
        summary = analyze_paired_results(rows)
        checks = summary["timing_checks"]["equal_input_checks"]
        self.assertEqual(checks["I-E"], {"n": 2, "different_indices": 0,
                                          "paired_outcomes": 2, "different_outcomes": 1})
        self.assertEqual(checks["J-F"]["different_outcomes"], 0)
        self.assertTrue(any("discordant" in w for w in summary["warnings"]))

    def test_offline_trace_captures_irreversible_loss(self):
        images = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        images[1, :, :, 1] = 255
        np.savez(self.tmp / "short.npz", images=images, evidence_indices=[1])
        s = run_offline(replace(self.cfg, history_budget=1), self.tmp, self.out)
        x = s["timing_checks"]["first_capacity_example"]
        self.assertEqual((x["episode_id"], x["block"], x["G"], x["K"]), ("short", 0, 2, 1))
        self.assertEqual(x["steps"][1]["G"]["evicted"], [1])
        self.assertEqual(x["steps"][3]["released"], [{"index": 1, "score": 1.0}])
        self.assertIn("K locked frame 1", (self.out / "report.html").read_text("utf8"))
        self.assertEqual(s["contrasts"]["I"]["evidence_covered"]["estimate_pp"], 100)
        self.assertIsNone(s["contrasts"]["I"]["task_success"]["estimate_pp"])

    def test_offline_does_not_score(self):
        h, evidence, _ = fixture("one")
        input_dir = self.tmp / "raw"
        f = input_dir / "one.npz"
        export_npz(f, h, evidence_indices=evidence)
        self.assertEqual(read_npz(f)[0].digest(), h.digest())
        with self.assertRaises(FileExistsError):
            export_npz(f, h)
        s = run_offline(self.cfg, input_dir, self.out)
        self.assertEqual(s["config"]["source"], "offline")
        self.assertIsNone(s["conditions"]["G"]["task_success"]["rate"])
        self.assertEqual(s["conditions"]["G"]["evidence_covered"]["n"], 1)
        rows = read_records(self.out / "episodes.jsonl")
        self.assertTrue(all(r["execution_status"] == "skipped" for r in rows))
        self.assertEqual(rows[0]["episode_id"], "one")

    def test_offline_unknown_evidence_is_not_a_failure(self):
        h, _, _ = fixture("one")
        np.savez(self.tmp / "one.npz", images=h.images)
        result = run_offline(load_config("full"), self.tmp, self.out)
        for c in result["conditions"].values():
            self.assertEqual(c["evidence_covered"]["n"], 0)
        self.assertEqual(result["pairs"]["A-B"]["selection"]["n"], 0)

    def test_history_cut_and_live_budget(self):
        rgb = np.zeros((81, 3, 4, 3), dtype=np.uint8)
        rgb[-1, ...] = 255
        obs = {"images": rgb, "wrist_images": rgb.copy(),
               "states": np.arange(81)[:, None], "task_goal": "hold"}
        h = from_pre_traj(obs, total_slots=32)
        for key in ("images", "wrist_images", "states"):
            mutated = obs[key].copy()
            mutated[-1] ^= 1
            other = from_pre_traj({**obs, key: mutated}, total_slots=32)
            self.assertEqual(h.digest(), other.digest())
            self.assertNotEqual(h.initial_observation_digest, other.initial_observation_digest)
        export_npz(self.tmp / "export.npz", h)
        loaded, _ = read_npz(self.tmp / "export.npz")
        self.assertEqual(loaded.initial_observation_digest, h.initial_observation_digest)
        self.assertEqual(h.images.shape[0], 80)
        self.assertFalse(h.images.any())
        self.assertEqual(len(h.default_indices), 31)
        self.assertEqual(h.aligned["states"][-1, 0], 79)
        kept = h.select(range(8))
        empty = h.select([])
        for step, count in [(80, 1), (81, 2), (110, 24)]:
            params = dict(step_idx=step, total_slots=32, prefix_slots=8)
            ids = gather_indices(kept, **params)
            live_only = gather_indices(empty, **params)
            self.assertEqual(ids[:8], list(range(8)))
            self.assertEqual(ids[8:], live_only)
            self.assertEqual(live_only, list(range(step - count + 1, step + 1)))
        with self.assertRaises(ValueError):
            gather_indices(kept, step_idx=80, total_slots=8, prefix_slots=8)
        with self.assertRaises(ValueError):
            gather_indices(kept, step_idx=79, total_slots=32, prefix_slots=8)

    def test_reset_each_arm_and_untouched_official_path(self):
        spy = SpyAdapter()
        cfg = replace(self.cfg, conditions=("A", "E"))
        run_panel(spy, cfg, ["a"], self.out)
        self.assertEqual(spy.events, [
            "load", ("clear", 7), "reset", "read", "execute",
            ("clear", 7), "reset", "read", "install", "execute"])
        self.assertEqual(len(spy.directories), 2)
        rows = read_records(self.out / "episodes.jsonl")
        self.assertEqual(rows[1]["effective_history_tokens"], 128)
        self.assertGreaterEqual(rows[1]["execution_wall_ms"], 0)
        self.assertEqual(rows[1]["task_success"], False)

    def test_detects_late_access_budget_drift_and_bad_resets(self):
        for fault in ("late_leak", "unequal", "changed_rgb", "changed_aux", "token_change",
                      "changed_initial", "capacity"):
            with self.subTest(fault=fault):
                path = self.tmp / fault
                with self.assertRaises(AuditError):
                    run_panel(SpyAdapter(fault), self.cfg, ["seed"], path)
                self.assertTrue((path / "aborted.json").is_file())
                self.assertFalse((path / "summary.json").exists())
                with self.assertRaises(AuditError):
                    analyze_run(path)

    def test_failure_is_distinct_from_negative_outcome(self):
        for fault, status, stage in (("timeout", "timeout", "execution"),
                                     ("failed_model", "error", "inference"),
                                     ("failed_env", "error", "simulator")):
            folder = self.tmp / fault
            summary = run_panel(SpyAdapter(fault), self.cfg, ["one"], folder)
            rows = read_records(folder / "episodes.jsonl")
            self.assertEqual(rows[0]["execution_status"], status)
            self.assertEqual(rows[0]["error_stage"], stage)
            self.assertIsNone(rows[0]["task_success"])
            self.assertEqual(rows[1]["execution_status"], "completed")
            self.assertIs(rows[1]["task_success"], False)
            self.assertEqual(summary["pairs"]["B-E"]["task_success"]["n"], 0)

    def test_annotation_does_not_guide_selection(self):
        h, evidence, _ = fixture("q")
        rows = plan(self.cfg, "q", h, evidence)
        changed = plan(self.cfg, "q", h, [0])
        for a, b in zip(rows, changed):
            for key in ("selected_indices", "eviction_trace", "preview_scores", "random_seed"):
                self.assertEqual(a[key], b[key])
        self.assertEqual(diagnostic_replacement([0, 3, 5], [2, 3], 6), [0, 4, 5])
        self.assertEqual(diagnostic_replacement([0, 3, 5], [1], 6), [0, 3, 5])
        with self.assertRaises(ValueError):
            diagnostic_replacement([0, 1], [1], 2)
        with self.assertRaises(ValueError):
            plan(load_config("diagnostic"), "x", h)
        with self.assertRaises(ValueError):
            History(h.images, {"target_coord": np.zeros((len(h.images), 2))})
        missing = plan(load_config("baseline"), "q", History(h.images), evidence)[0]
        self.assertIsNone(missing["evidence_covered"])
        self.assertIsNone(missing["evidence_recall"])

    def test_numpy_annotation_ids_normalized_once_for_all_arms(self):
        cfg = load_config("diagnostic")
        with self.assertRaisesRegex(ValueError, "Annotation IDs"):
            run_panel(SpyAdapter(), cfg, ["1"], self.out, annotations={1: [1, 3]})
        run_panel(SpyAdapter(), cfg, ["1"], self.out, annotations={"1": np.array([1, 3])})
        rows = read_records(self.out / "episodes.jsonl")
        self.assertEqual([r["evidence_indices"] for r in rows], [[1, 3]] * 3)
        self.assertEqual(rows[-1]["evidence_covered"], False)

    def test_mutated_records_and_incomplete_panel(self):
        run_synthetic(self.cfg, 2, self.out)
        log = self.out / "episodes.jsonl"
        original = log.read_text("utf8")
        with self.assertRaises(ValueError):
            analyze_paired_results([r for r in read_records(log) if r["condition"] != "K"])
        for key, value in [("eviction_trace", []), ("preview_release_times", []),
                           ("history_digest", "0" * 64), ("task_success", "false"),
                           ("effective_history_tokens", 999), ("selected_indices", [0])]:
            with self.subTest(key=key):
                rows = [json.loads(line) for line in original.splitlines()]
                rows[1][key] = value
                log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
                with self.assertRaises(AuditError):
                    analyze_run(self.out)
        log.write_text("\n".join(original.splitlines()[6:]), encoding="utf8")
        with self.assertRaises(AuditError):
            analyze_run(self.out)

    def test_invalid_configuration_and_inputs(self):
        for override in ({"history_budget": 0}, {"conditions": ["F", "F"]},
                         {"threshold": float("nan")}, {"conditions": ["A", "Full"]}):
            with self.assertRaises(ValueError):
                replace(self.cfg, **override)
        with self.assertRaises(ValueError):
            History(np.zeros((5, 4, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            run_panel(SpyAdapter(), Config("x", "y", ("E",)), ["1", "1"], self.out)
        with self.assertRaises(ValueError):
            plan(self.cfg, "q", History(fixture("q")[0].images[:7]))
