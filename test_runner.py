import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import ledger
import models
import policy
import runner
import tasks as tasks_mod


SAMPLE = Path(__file__).parent / "tasks" / "sample-tasks.jsonl"


class RunnerTests(unittest.TestCase):
    def test_live_repair_diagnostics_are_bounded_to_one_retry(self):
        import harnesses
        outcomes = [harnesses.RunOutcome("wrong",1,10,5,True),
                    harnesses.RunOutcome("fixed",1,20,5,True)]
        feedback_calls=[]
        def feedback(task,artifact):
            feedback_calls.append((task.task_id,artifact))
            return 'PUBLIC DIAGNOSTIC'
        with tempfile.TemporaryDirectory() as d:
            with patch.object(harnesses,'run_harness',side_effect=outcomes) as run, \
                 patch.object(harnesses,'verify',side_effect=[(False,'fail'),(True,'ok')]):
                path=runner.run_batch(self.task_list[:1],'mock',policy.default_policy_set(),
                    Path(d)/'run',seed=1,repair_on_failure=True,repair_feedback_factory=feedback)
            self.assertEqual(feedback_calls,[(self.task_list[0].task_id,'wrong')])
            self.assertIsNone(run.call_args_list[0].kwargs['repair_feedback'])
            self.assertEqual(run.call_args_list[1].kwargs['repair_feedback'],'PUBLIC DIAGNOSTIC')
            rows=ledger.load_ledger(path)
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['feedback_time_sec'],0)
            self.assertGreaterEqual(rows[1]['feedback_time_sec'],0)

    def test_repair_is_one_same_model_retry_and_preserves_both_artifacts(self):
        import harnesses
        outcomes = [harnesses.RunOutcome("wrong", 1, 10, 5, True),
                    harnesses.RunOutcome("fixed", 1, 20, 5, True)]
        with tempfile.TemporaryDirectory() as d:
            with patch.object(harnesses, "run_harness", side_effect=outcomes) as run:
                with patch.object(harnesses, "verify", side_effect=[(False, "hidden"), (True, "ok")]):
                    path = runner.run_batch(self.task_list[:1], "mock",
                        policy.default_policy_set(), Path(d)/"run", seed=1,
                        repair_on_failure=True)
            rows = ledger.load_ledger(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["model"], rows[1]["model"])
            self.assertEqual(rows[1]["retry_kind"], "repair")
            self.assertIsNone(rows[1]["escalated_from"])
            self.assertEqual(run.call_args.kwargs["repair_artifact"], "wrong")
            self.assertEqual([r["input_tokens"] for r in rows], [10, 20])
            self.assertEqual([(path.parent/r["artifact"]).read_text(encoding="utf-8")
                              for r in rows], ["wrong", "fixed"])

    def test_infrastructure_error_preserves_attempt_without_training_policy(self):
        import harnesses
        policies = policy.default_policy_set()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"run"
            with patch.object(harnesses, "verify", side_effect=
                              harnesses.VerifierInfrastructureError("exit=2")):
                with self.assertRaises(harnesses.VerifierInfrastructureError):
                    runner.run_batch(self.task_list[:1], "mock", policies, out,
                                     seed=1, repair_on_failure=True)
            rows = ledger.load_ledger(out/"ledger.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]["verified"])
            self.assertGreater(rows[0]["cost_usd"], 0)
            self.assertTrue((out/rows[0]["artifact"]).is_file())
            self.assertTrue(all(not p.estimates for p in policies.values()))

    def setUp(self):
        self.task_list = tasks_mod.load_tasks(SAMPLE)

    def test_mock_run_writes_valid_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            outdir = Path(d) / "run-001"
            path = runner.run_batch(self.task_list, "mock",
                                    policy.default_policy_set(), outdir, seed=1)
            records = ledger.load_ledger(path)
            self.assertGreaterEqual(len(records), len(self.task_list))
            for record in records:
                self.assertTrue(record["simulated"])
                self.assertEqual(record["adapter_kind"], "mock")
            self.assertTrue((outdir / "policy.json").is_file())

    def test_timing_separates_inference_and_verification(self):
        with tempfile.TemporaryDirectory() as d:
            # Five clock observations: start, inference end, verification start,
            # verification end, attempt end. Verification cannot disappear from
            # the total, nor be charged as model inference time.
            with patch.object(runner.time, "monotonic",
                              side_effect=[10.0, 12.0, 12.0, 15.0, 15.0]):
                path = runner.run_batch(
                    self.task_list[:1], "mock", policy.default_policy_set(),
                    Path(d) / "timed", seed=1, escalate=False)
            record = ledger.load_ledger(path)[0]
            self.assertEqual(record["wall_time_sec"], 2.0)
            self.assertEqual(record["verification_time_sec"], 3.0)
            self.assertEqual(record["attempt_time_sec"], 5.0)
            for field in ("verification_time_sec", "attempt_time_sec"):
                for invalid in (float("nan"), float("inf"), -1, True):
                    with self.subTest(field=field, value=invalid):
                        with self.assertRaises(ValueError):
                            ledger.validate_record({**record, field: invalid})
            with self.assertRaises(ValueError):
                ledger.validate_record({**record, "attempt_time_sec": 2.0})
            legacy = {k: v for k, v in record.items()
                      if k not in ("verification_time_sec", "attempt_time_sec")}
            ledger.validate_record(legacy)

    def test_artifacts_persisted_and_referenced(self):
        with tempfile.TemporaryDirectory() as d:
            outdir = Path(d) / "run-001"
            path = runner.run_batch(self.task_list[:2], "mock",
                                    policy.default_policy_set(), outdir, seed=1)
            for record in ledger.load_ledger(path):
                rel = record["artifact"]
                self.assertTrue(rel is None or rel.startswith("artifacts/"))
                if rel is None:
                    continue
                saved = outdir / rel
                self.assertTrue(saved.is_file(), f"{rel} referenced but not written")
                safe = re.sub(r"[^A-Za-z0-9._-]", "_", record["task_id"])
                self.assertIn(safe, rel)
                self.assertGreater(len(saved.read_text(encoding="utf-8")), 0)

    def test_harness_filter_limits_candidates(self):
        with tempfile.TemporaryDirectory() as d:
            path = runner.run_batch(self.task_list[:2], "mock",
                                    policy.default_policy_set(), Path(d) / "h",
                                    seed=1, factorial=True, reps=1,
                                    harness_names=["generic-harness"])
            for record in ledger.load_ledger(path):
                self.assertEqual(record["harness"], "generic-harness")

    def test_artifact_path_sanitize(self):
        with tempfile.TemporaryDirectory() as d:
            outdir = Path(d) / "run"
            spec = models.MODEL_CATALOG["mock-cheap"]
            harness = __import__("harnesses").harnesses_for("requirements-gen")[0]
            rel = runner._artifact_relpath(outdir, "weird/id with space",
                                           spec, harness, 1, "model text")
            self.assertNotIn(" ", rel)
            self.assertNotIn("/", rel.split("artifacts/")[-1].split("/")[0])
            self.assertTrue((outdir / rel).read_text(encoding="utf-8") == "model text")
            self.assertIsNone(runner._artifact_relpath(outdir, "x", spec,
                                                       harness, 1, ""))

    def test_run_is_deterministic_per_seed(self):
        with tempfile.TemporaryDirectory() as d:
            a = runner.run_batch(self.task_list, "mock",
                                 policy.default_policy_set(), Path(d) / "a", seed=5)
            b = runner.run_batch(self.task_list, "mock",
                                 policy.default_policy_set(), Path(d) / "b", seed=5)
            ra = [{k: v for k, v in r.items() if k not in ("run_id", "wall_time_sec", "verification_time_sec", "attempt_time_sec")}
                  for r in ledger.load_ledger(a)]
            rb = [{k: v for k, v in r.items() if k not in ("run_id", "wall_time_sec", "verification_time_sec", "attempt_time_sec")}
                  for r in ledger.load_ledger(b)]
            self.assertEqual(ra, rb)

    def test_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as d:
            outdir = Path(d) / "run-001"
            outdir.mkdir()
            with self.assertRaises(FileExistsError):
                runner.run_batch(self.task_list, "mock",
                                 policy.default_policy_set(), outdir, seed=1)

    def test_policy_updates_persist(self):
        with tempfile.TemporaryDirectory() as d:
            policies = policy.default_policy_set()
            runner.run_batch(self.task_list[:3], "mock", policies,
                             Path(d) / "run", seed=1)
            fn = policies["requirements-gen"]
            self.assertTrue(any(e.n > 0 for e in fn.estimates.values()))

    def test_factorial_runs_all_cells(self):
        with tempfile.TemporaryDirectory() as d:
            path = runner.run_batch(self.task_list[:2], "mock",
                                    policy.default_policy_set(),
                                    Path(d) / "run", seed=1,
                                    factorial=True, reps=2)
            records = ledger.load_ledger(path)
            # 2 tasks x 3 models x 2 harnesses x 2 reps
            self.assertEqual(len(records), 2 * 3 * 2 * 2)
            combos = {(r["task_id"], r["model"], r["harness"], r["attempt"])
                      for r in records}
            self.assertEqual(len(combos), len(records))
            self.assertTrue(all(r["escalated_from"] is None for r in records))

    def test_budget_cap_stops_batch(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(runner.BudgetExceeded):
                runner.run_batch(self.task_list, "mock",
                                 policy.default_policy_set(),
                                 Path(d) / "run", seed=1,
                                 factorial=True, reps=2, budget_usd=0.0001)
            records = ledger.load_ledger(Path(d) / "run" / "ledger.jsonl")
            self.assertLess(len(records), len(self.task_list) * 3 * 2 * 2)
            self.assertTrue((Path(d) / "run" / "policy.json").is_file())

    def test_escalation_records_second_attempt(self):
        # Force the cheapest model to always fail by seeding its estimate down;
        # frontier must then appear as an escalated attempt somewhere.
        with tempfile.TemporaryDirectory() as d:
            policies = policy.default_policy_set()
            cheap = models.MODEL_CATALOG["mock-cheap"]
            for fn in policies.values():
                for _ in range(8):
                    fn.update(cheap, __import__("harnesses").GENERIC_HARNESS,
                              False, 0.001)
            path = runner.run_batch(self.task_list, "mock", policies,
                                    Path(d) / "run", seed=2)
            records = ledger.load_ledger(path)
            escalated = [r for r in records if r["escalated_from"]]
            self.assertTrue(escalated)
            self.assertTrue(all(r["attempt"] == 2 for r in escalated))


if __name__ == "__main__":
    unittest.main()
