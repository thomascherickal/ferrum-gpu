"""Tests for quick.py: which crates a change touches and what the fast loop runs."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import quick as q


class QuickTests(unittest.TestCase):
    def test_changed_files_are_the_tracked_changes_plus_the_untracked_ones_once_each(self):
        outputs = iter(["a/x.rs\nb/y.rs\n", "b/y.rs\nc/z.rs\n"])
        with mock.patch.object(q.runner, "captured", lambda cmd: next(outputs)):
            self.assertEqual(q.changed_files(), ["a/x.rs", "b/y.rs", "c/z.rs"])

    def test_crates_are_the_top_directories_that_have_a_manifest_in_order_once(self):
        paths = ["ferrum_b/src/a.rs", "docs/x.md", "ferrum_a/t.rs", "ferrum_b/src/b.rs", "readme.md"]
        self.assertEqual(q.crates(paths, lambda d: d.startswith("ferrum_")), ["ferrum_b", "ferrum_a"])
        self.assertEqual(q.crates(["readme.md"], lambda d: True), [])

    def test_a_manifest_means_a_crate_but_not_the_separate_studio_workspace(self):
        self.assertTrue(q.has_manifest("ferrum_wgpu"))
        self.assertFalse(q.has_manifest("ferrum_gpu_studio"))
        self.assertFalse(q.has_manifest("docs"))

    def test_the_commands_are_the_checks_alone_or_the_checks_then_one_nextest_run(self):
        self.assertEqual(len(q.commands([])), 2)
        last = q.commands(["a", "b"])[-1]
        self.assertEqual(last, ["cargo", "nextest", "run", "--no-fail-fast", "-p", "a", "-p", "b"])

    def run_main(self, statuses, packages):
        ran = []

        def fake_run(cmd):
            ran.append(cmd)
            return next(statuses)

        with mock.patch.object(q, "changed_files", lambda: [f"{p}/x.rs" for p in packages]), \
                mock.patch.object(q, "has_manifest", lambda d: True), mock.patch.object(q.runner, "run", fake_run):
            return q.main(), ran

    def test_main_stops_at_the_first_failing_command_and_passes_when_all_pass(self):
        status, ran = self.run_main(iter([0, 1]), ["ferrum_a"])
        self.assertEqual((status, len(ran)), (1, 2))
        status, ran = self.run_main(iter([0, 0, 0]), ["ferrum_a"])
        self.assertEqual((status, len(ran)), (0, 3))
        status, ran = self.run_main(iter([0, 0]), [])
        self.assertEqual((status, len(ran)), (0, 2))


if __name__ == "__main__":
    unittest.main()
