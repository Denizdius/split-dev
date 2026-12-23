"""DEPO command line: a wrong option stops DEPO with a clear message before the application starts."""

import os
import subprocess
import sys
import tempfile
import unittest

DEPO = os.path.abspath(sys.argv.pop(1))


def run(*args, config=None):
    with tempfile.TemporaryDirectory() as cwd:
        if config is not None:
            with open(os.path.join(cwd, "config.yaml"), "w") as f:
                f.write(config)
        p = subprocess.run([DEPO, *args], cwd=cwd, capture_output=True, text=True, timeout=30)
        return p.returncode, p.stdout, p.stderr, os.path.exists(os.path.join(cwd, "started"))


class WrongOptions(unittest.TestCase):
    def assert_rejected(self, options, reason, config=None):
        code, _, err, started = run(*options, "touch", "started", config=config)
        self.assertEqual(code, 1, err)
        self.assertIn("[DEPO]", err)
        self.assertIn(reason, err)
        self.assertFalse(started)

    def test_unknown_option(self):
        self.assert_rejected(["--nope"], "--nope")

    def test_single_dash(self):
        self.assert_rejected(["-gss"], "-gss")

    def test_bad_value(self):
        self.assert_rejected(["--max-perf-loss", "five"], "max-perf-loss")

    def test_limit_out_of_range(self):
        self.assert_rejected(["--max-perf-loss", "100"], "[0, 100)")

    def test_removed_option_names_the_new_one(self):
        for old in ("--en-perf-limit", "--en-perf-3"):
            self.assert_rejected([old], old + " was removed; use --max-perf-loss")
            self.assert_rejected([old + "=5"], old + " was removed; use --max-perf-loss")
            self.assert_rejected([old, "--max-perf-loss", "5"], old + " was removed; use --max-perf-loss")

    def test_limit_with_other_metric(self):
        for metric in ("--edp", "--eds"):
            self.assert_rejected([metric, "--max-perf-loss", "5"], "energy metric only")
            self.assert_rejected(["--no-tuning", metric, "--max-perf-loss", "5"], "energy metric only")

    def test_limit_with_other_metric_in_config(self):
        for metric in (1, 2):
            self.assert_rejected(["--max-perf-loss", "5"], "config.yaml has targetMetric: %d" % metric,
                                 config="targetMetric: %d\n" % metric)
            self.assert_rejected(["--no-tuning", "--max-perf-loss", "5"], "config.yaml has targetMetric: %d" % metric,
                                 config="targetMetric: %d\n" % metric)


# Without an application DEPO prints the chosen metric and stops.
class PerformanceLimit(unittest.TestCase):
    def metric_line(self, *options, config=None):
        code, out, err, _ = run(*options, config=config)
        self.assertEqual(code, 1)
        self.assertIn("No application command given", err)
        return [line for line in out.splitlines() if "metric" in line]

    def test_max_perf_loss_alone_is_enough(self):
        limit = ["Using ENERGY metric with a performance-loss limit of 5%."]
        self.assertEqual(self.metric_line("--max-perf-loss", "5"), limit)
        self.assertEqual(self.metric_line("--max-perf-loss=5"), limit)
        self.assertEqual(self.metric_line("--en", "--max-perf-loss", "5"), limit)

    def test_energy_metric_in_config_is_fine(self):
        self.assertEqual(self.metric_line("--max-perf-loss", "5", config="targetMetric: 0\n"),
                         ["Using ENERGY metric with a performance-loss limit of 5%."])

    def test_no_limit_by_default(self):
        self.assertEqual(self.metric_line(), ["Using ENERGY metric by default."])
        self.assertEqual(self.metric_line("--edp"), ["Using ENERGY DELAY PRODUCT metric as selected."])


if __name__ == "__main__":
    unittest.main()
