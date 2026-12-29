"""Causal access, storage accounting and independent small-instance checks."""
import json
import random
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from experiments.robot_preview.scheduler import (
    PreviewSelector, compute_preview, preview_scores, select_history, select_indices,
)


class RGBPreviewTests(unittest.TestCase):
    def test_difference_signed_normalized_and_first(self):
        dark = np.zeros((6, 6, 3), dtype=np.uint8)
        light = np.full_like(dark, 255)
        red = dark.copy()
        red[:, :, 0] = 255
        frames = [light, dark, red, red, light]
        scores = preview_scores(iter(frames), size=2)
        self.assertEqual(scores, [0.0, 1.0, 1 / 3, 0.0, 2 / 3])
        for i, frame in enumerate(frames):
            prev = None if i == 0 else frames[i - 1]
            self.assertEqual(compute_preview(frame, prev, size=2), scores[i])

    def test_green_rule_including_boundaries_and_resize(self):
        rgb = np.array([[[88, 128, 88], [0, 127, 0]],
                        [[89, 128, 0], [0, 128, 89]]], dtype=np.uint8)
        self.assertEqual(compute_preview(rgb, method="visibility", size=2), 0.25)
        dots = np.zeros_like(rgb)
        dots[0, 0] = [0, 255, 0]
        self.assertEqual(preview_scores([dots], method="visibility", size=1), [0.0])
        self.assertEqual(preview_scores([dots], method="visibility", size=2), [0.25])
        # Swapping pixels with identical average RGB vanishes at resolution 1.
        self.assertEqual(compute_preview(dots[::-1], dots, size=1), 0.0)

    def test_bad_inputs(self):
        valid = np.zeros((1, 1, 3), dtype=np.uint8)
        bad = [valid.astype(float), valid[:, :, 0], valid[:, :, :2], valid[:0], [valid]]
        for frame in bad:
            with self.assertRaises(ValueError):
                compute_preview(frame)
            with self.assertRaises(ValueError):
                compute_preview(valid, frame)
        for kwargs in ({"size": 0}, {"size": 2.5}, {"size": True}, {"method": "gt"}):
            with self.assertRaises(ValueError):
                preview_scores([], **kwargs)

    def test_offline_and_lazy_rgb_agree(self):
        frames = np.random.default_rng(3).integers(256, size=(11, 4, 4, 3), dtype=np.uint8)
        options = dict(history_budget=3, preview_delay=2, candidate_capacity=2, threshold=0.2)
        for method in ("difference", "visibility"):
            scores = preview_scores(frames, method=method, size=4)
            result = select_indices(len(frames), scores, **options)
            self.assertEqual(select_history(frames, preview_method=method, size=4, **options),
                             result)
            self.assertEqual(select_history(frames, scores, **options), result)

    def test_zero_reads_when_previews_unavailable(self):
        class Unreadable:
            def __len__(self):
                return 5

            def __getitem__(self, i):
                raise AssertionError("Read unexpected data")

        for mode in ("uniform", "latest", "random", "preview"):
            opts = dict(history_budget=2, preview_delay=5, sampling_mode=mode)
            self.assertEqual(select_history(Unreadable(), **opts),
                             select_indices(5, Unreadable(), **opts))
            with self.assertRaises(ValueError):
                select_history(np.zeros((5, 3, 3, 3), dtype=float), **opts)
            with self.assertRaises(ValueError):
                select_indices(5, np.zeros((5, 1)), **opts)


class SelectionTests(unittest.TestCase):
    def test_baselines_and_local_random_seed(self):
        state = random.getstate()
        for mode, expected in (("uniform", [1, 5, 9]), ("latest", [8, 9, 10]),
                               ("random", sorted(random.Random(19).sample(range(11), 3)))):
            kwargs = dict(history_budget=3, sampling_mode=mode, seed=19)
            actual = select_indices(11, **kwargs)
            self.assertEqual(actual, {"selected_indices": expected, "release_times": [],
                                      "eviction_trace": []})
            self.assertEqual(select_indices(11, **kwargs), actual)
        self.assertEqual(random.getstate(), state)

    def test_equal_length_and_budget(self):
        for mode in ("uniform", "latest", "random", "preview"):
            result = select_indices(4, [1] * 4, history_budget=4, sampling_mode=mode,
                                    preview_delay=4)
            self.assertEqual(result["selected_indices"], [0, 1, 2, 3])

    def test_ties_and_uneven_blocks(self):
        # [0,3), [3,7), [7,11). High scores tie even at different magnitudes.
        scores = [0, 0.01, 1, 0.001, 0.009, 0, 0, 0, 0, 0.3, 0.9]
        actual = select_indices(11, scores, history_budget=3, candidate_capacity=2)
        self.assertEqual(actual["selected_indices"], [1, 3, 9])
        rows = actual["eviction_trace"]
        self.assertEqual([r["t"] for r in rows if r["locked"] is not None], [2, 6, 10])
        self.assertEqual([r["survivors"] for r in rows if r["locked"] is not None],
                         [[], [], []])

    def test_release_precedes_eviction_and_stale_score_cannot_restore(self):
        scores = [0, 1, 0, 0]
        one = select_indices(4, scores, history_budget=1, preview_delay=2)
        trace = one["eviction_trace"]
        self.assertEqual(trace[1]["evicted"], [1])  # Unknown loses to earlier unknown.
        self.assertEqual(trace[2]["evicted"], [0])  # Newly known low loses to unknown.
        self.assertEqual(trace[3]["released"], [{"index": 1, "score": 1.0}])
        self.assertEqual(one["selected_indices"], [2])
        two = select_indices(4, scores, history_budget=1, preview_delay=2,
                             candidate_capacity=2)
        self.assertEqual(two["selected_indices"], [1])

    def test_lock_is_irreversible_across_blocks(self):
        result = select_indices(6, [0, 1, 0, 0, 0, 0], history_budget=2,
                                candidate_capacity=3, preview_delay=3)
        trace = result["eviction_trace"]
        self.assertEqual(trace[2]["locked"], 0)
        self.assertEqual(trace[4]["released"], [{"index": 1, "score": 1.0}])
        self.assertEqual(result["selected_indices"], [0, 3])
        self.assertEqual(result["release_times"], [3, 4, 5, 6, 7, 8])

    def test_future_mutation_does_not_change_prefix(self):
        a, b = [0] * 9, [0] * 3 + [1] * 6
        options = dict(history_budget=1, candidate_capacity=2, preview_delay=2)
        first, second = (select_indices(9, x, **options) for x in (a, b))
        self.assertEqual(first["eviction_trace"][:5], second["eviction_trace"][:5])
        self.assertNotEqual(first["selected_indices"], second["selected_indices"])

    def test_fetch_exactly_when_due(self):
        # A prefix-equivalence test alone could miss eager reads of the whole array.
        operations = []

        class Scores:
            def __len__(self):
                return 5

            def __getitem__(self, i):
                operations.append(("read", i))
                return 0

        original = PreviewSelector.step

        def step(instance, score):
            row = original(instance, score)
            operations.append(("step", row["t"]))
            return row

        with patch.object(PreviewSelector, "step", step):
            select_indices(5, Scores(), history_budget=1, preview_delay=2)
        self.assertEqual(operations, [("step", 0), ("step", 1), ("read", 0), ("step", 2),
                                      ("read", 1), ("step", 3), ("read", 2), ("step", 4)])
        operations.clear()
        late = select_indices(5, Scores(), history_budget=2, preview_delay=10)
        self.assertEqual(late["selected_indices"], [0, 2])
        self.assertEqual(operations, [])

    def test_streaming_lifecycle_and_native_json(self):
        online = PreviewSelector(3, history_budget=1, preview_delay=1)
        with self.assertRaises(RuntimeError):
            online.result()
        with self.assertRaises(ValueError):
            online.step(0.1)
        first_row = online.step()
        with self.assertRaises(ValueError):
            online.step()
        online.step(np.float32(0.5))
        online.step(np.uint8(0))
        with self.assertRaises(RuntimeError):
            online.step(0)
        result = online.result()
        self.assertEqual(result["eviction_trace"][0], first_row)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result, select_indices(np.int64(3), [0.5, 0, 0], history_budget=1,
                                                preview_delay=np.int64(1)))

    def test_invalid_configs_and_due_scores(self):
        for name, value in (("length", 0), ("length", True), ("length", 1.2),
                            ("history_budget", 0), ("history_budget", 3),
                            ("candidate_capacity", 0), ("candidate_capacity", 0.2),
                            ("preview_delay", -1), ("preview_delay", False),
                            ("sampling_mode", "oracle"), ("seed", -1)):
            kwargs = dict(length=2, preview_scores=[0, 0], history_budget=1)
            kwargs[name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                select_indices(**kwargs)
        for bad in (-0.1, 1.1, float("nan"), float("inf"), -float("inf"), "0", True):
            with self.assertRaises(ValueError):
                select_indices(1, [bad], history_budget=1)
            with self.assertRaises(ValueError):
                select_indices(1, [0], history_budget=1, threshold=bad)
        for missing in (None, [], [0, 1]):
            with self.assertRaises(ValueError):
                select_indices(1, missing, history_budget=1)

    def test_short_delays_have_capacity_invariant_selections(self):
        for n in range(1, 9):
            for bits, budget, delay in product(product((0, 1), repeat=n),
                                                range(1, n + 1), (0, 1)):
                outputs = [select_indices(n, bits, history_budget=budget,
                                          candidate_capacity=k, preview_delay=delay)
                           for k in (1, 2)]
                self.assertEqual(outputs[0]["selected_indices"], outputs[1]["selected_indices"])

    def test_exhaustive_against_independent_discard_rule(self):
        # Enumerate binary streams. Rebuild each pool using due times directly
        # and repeatedly discard the youngest member of the worst live class.
        for n in range(1, 6):
            for bits, budget, k, delay in product(product((0, 1), repeat=n),
                                                 range(1, n + 1), (1, 2, 3), range(n + 2)):
                actual = select_indices(n, bits, history_budget=budget,
                                        candidate_capacity=k, preview_delay=delay)
                rows = actual["eviction_trace"]
                chosen = []
                self.assertEqual(len(rows), n)
                for block in range(budget):
                    live = set()
                    end = (block + 1) * n // budget
                    for t in range(block * n // budget, end):
                        live.add(t)
                        discarded = set()
                        closing = t == end - 1
                        while len(live) > (1 if closing else k):
                            unknown = {i for i in live if i + delay > t}
                            low = {i for i in live - unknown if bits[i] == 0}
                            loser = max(low or unknown or live)
                            live.remove(loser)
                            discarded.add(loser)
                        locked = live.pop() if closing else None
                        if closing:
                            chosen.append(locked)
                        row = rows[t]
                        self.assertEqual((row["t"], row["block"], row["candidate_capacity"]),
                                         (t, block, k))
                        self.assertEqual(row["locked"], locked)
                        self.assertCountEqual(row["survivors"], live)
                        self.assertCountEqual(row["evicted"], discarded)
                self.assertEqual(actual["selected_indices"], chosen)
