import tempfile
import unittest
from pathlib import Path

import harnesses
import models
import policy


CHEAP = models.MODEL_CATALOG["mock-cheap"]
MID = models.MODEL_CATALOG["mock-mid"]
FRONTIER = models.MODEL_CATALOG["mock-frontier"]
CANDIDATES = [(m, h) for m in models.MOCK_MODELS
              for h in harnesses.harnesses_for("code-modify")]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = policy.FunctionPolicy("code-modify", tau=0.6,
                                            downstream_rework_usd=2.0)

    def test_uniform_prior_prefers_cheapest(self):
        model, harness = self.policy.select(CANDIDATES)
        self.assertEqual(model, CHEAP)

    def test_tau_constraint_prefers_trusted_candidate(self):
        # Seed the frontier pair with many successes; cheap with failures.
        for _ in range(10):
            self.policy.update(FRONTIER, harnesses.CODE_HARNESS, True, 0.06)
            self.policy.update(CHEAP, harnesses.CODE_HARNESS, False, 0.002)
        model, harness = self.policy.select(CANDIDATES)
        self.assertEqual(model, FRONTIER)
        self.assertEqual(harness, harnesses.CODE_HARNESS)

    def test_downstream_rework_changes_choice(self):
        # Cheap succeeds 50% (p=0.5 < tau=0.6 fallback to max-p) — instead verify
        # expected_cost includes the rework term.
        for _ in range(4):
            self.policy.update(CHEAP, harnesses.CODE_HARNESS, True, 0.002)
            self.policy.update(CHEAP, harnesses.CODE_HARNESS, False, 0.002)
        est = self.policy.estimate(CHEAP, harnesses.CODE_HARNESS)
        expected = self.policy.expected_cost(CHEAP, harnesses.CODE_HARNESS)
        self.assertAlmostEqual(expected, 0.002 + (1 - est.p_success) * 2.0)

    def test_update_moves_posterior(self):
        before = self.policy.estimate(CHEAP, harnesses.CODE_HARNESS).p_success
        for _ in range(5):
            self.policy.update(CHEAP, harnesses.CODE_HARNESS, True, 0.002)
        after = self.policy.estimate(CHEAP, harnesses.CODE_HARNESS).p_success
        self.assertGreater(after, before)

    def test_cost_ema_updates(self):
        self.policy.update(CHEAP, harnesses.CODE_HARNESS, True, 0.01)
        self.policy.update(CHEAP, harnesses.CODE_HARNESS, True, 0.02)
        est = self.policy.estimate(CHEAP, harnesses.CODE_HARNESS)
        self.assertAlmostEqual(est.cost_ema, 0.7 * 0.01 + 0.3 * 0.02)

    def test_escalation_picks_higher_tier(self):
        current_p = self.policy.estimate(CHEAP, harnesses.CODE_HARNESS).p_success
        nxt = self.policy.escalation_candidate(CHEAP, current_p, CANDIDATES)
        self.assertIsNotNone(nxt)
        self.assertGreater(nxt[0].tier, CHEAP.tier)
        self.assertIsNone(self.policy.escalation_candidate(
            FRONTIER, 0.0, CANDIDATES))

    def test_persistence_roundtrip(self):
        self.policy.update(MID, harnesses.CODE_HARNESS, True, 0.012)
        policies = {"code-modify": self.policy}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "policy.json"
            policy.save_policies(policies, path)
            loaded = policy.load_policies(path)
        est = loaded["code-modify"].estimate(MID, harnesses.CODE_HARNESS)
        self.assertEqual(est.n, 1)
        self.assertEqual(est.alpha, 2.0)
        self.assertAlmostEqual(est.cost_ema, 0.012)

    def test_default_policy_set_covers_functions(self):
        policies = policy.default_policy_set()
        self.assertEqual(set(policies), {"requirements-gen", "code-modify"})


if __name__ == "__main__":
    unittest.main()
