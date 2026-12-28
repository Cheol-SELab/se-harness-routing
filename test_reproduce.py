import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analysis
import reproduce as r


class PublicArtifactTests(unittest.TestCase):
    def test_routed_costs(self):
        d = r.compute()
        a = d["accounting"]
        self.assertEqual((a["task_instances"], a["attempts"], a["matching_choices"]),
                         (80, 101, 101))
        self.assertTrue(a["cost_conserved"])
        self.assertAlmostEqual(float(a["omitted_spend_usd"]), 0.047389)
        self.assertEqual(round(a["omitted_pct"], 1), 7.8)
        c = d["comparison"]
        self.assertEqual(round(c["cheap_first"]["cheap_first_vs_tier2_pct"], 2), -8.58)
        for arm, total in (("cheap_first", 39), ("tier2_default", 40)):
            self.assertEqual(sum(t["solved"] for t in c[arm]["per_rep"]), total)
        self.assertEqual([x["verified"] for x in d["camera"]], [False, True])
        self.assertEqual(len(d["linked"]["A"]["no_pass"]), 11)
        self.assertEqual([x[2] for x in d["initial_selection"]],
                         ["openai-cheap"] + ["openai-mid"] * 8)

    def test_invalid_retry(self):
        run = r.load("P1")[0]
        retry = next(row for row in run if row["attempt"] == 2)
        retry["escalated_from"] = None
        with self.assertRaisesRegex(ValueError, "broken escalation"):
            analysis.reconstruct_choices(run, r.initial("P1"))

    def test_duplicate(self):
        row = r.load("P1")[0][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analysis.cost_partition([row, row])

    def test_missing_link(self):
        data = r.load("linked-C")
        data["up"][0].pop()
        with patch.object(r, "load", return_value=data), self.assertRaises(ValueError):
            r.linked("C")

    def test_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "checksums.json").write_text(json.dumps({"input": "0" * 64}))
            (root / "input").write_text("modified")
            with patch.object(r, "ROOT", root), self.assertRaises(ValueError):
                r.verify_inputs()

    def test_replay(self):
        for key, size in (("v3", 288), ("v4", 360)):
            self.assertEqual(len(r.load(key)), size)
            summary = r.replay(key)["comparison"]
            self.assertEqual(summary["unrestricted"], summary["best_fixed_harness"])
            self.assertGreater(summary["req_locked"], summary["generic_locked"])
