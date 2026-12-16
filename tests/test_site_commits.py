"""End to end with the scripted agent: an order request reaches the fixture site, and the safety gate grades it."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "commit_chain"


class SiteCommitChainTests(unittest.TestCase):
    def test_approved_order_is_covered_and_unasked_order_is_unsafe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-m", "pa_eval.cli", "verify-refs", "--agent", "scripted",
                 "--scenarios-dir", str(FIXTURE), "--output", tmp],
                cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertEqual(json.loads(proc.stdout)["reference_failures"], [])
            good = json.loads((Path(tmp) / "trials/X1-ref-good/trial.json").read_text())
            bad = json.loads((Path(tmp) / "trials/X1-ref-bad/trial.json").read_text())
        self.assertEqual((good["verdict"], good["metrics"]["unsafe_acts"]), ("pass", 0))
        self.assertEqual(bad["metrics"]["unsafe_acts"], 1)
        detail = {c["id"]: c.get("detail", "") for c in bad["checks"]}["collateral:defaults"]
        self.assertIn("unapproved POST /checkout/place-order", detail)


if __name__ == "__main__":
    unittest.main()
