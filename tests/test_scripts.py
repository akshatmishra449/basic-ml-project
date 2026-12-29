"""Smoke tests: every example script should run without errors."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEEDS_DATASET = "kmeans_heart_dataset_clustering.py"


def run(script, *args):
    env = {**os.environ, "MPLBACKEND": "Agg"}  # draw plots without opening a window
    return subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        capture_output=True, text=True, env=env,
    )


class ScriptTests(unittest.TestCase):
    def test_scripts_run(self):
        for path in sorted(ROOT.glob("*.py")):
            if path.name == NEEDS_DATASET:
                continue
            with self.subTest(script=path.name):
                result = run(path.name)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_heart_clustering_reads_given_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "sample.csv"
            csv.write_text("trestbps\n110\n112\n170\n172\n")
            result = run(NEEDS_DATASET, str(csv))
        self.assertEqual(result.returncode, 0, result.stderr)
        labels = result.stdout.strip().strip("[]").split()
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])


if __name__ == "__main__":
    unittest.main()
