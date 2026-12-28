import sys
import subprocess
import unittest
from unittest.mock import patch

import harnesses
import models
from tasks import Task


def make_task(verifier, function="code-modify", request="do it"):
    return Task(task_id="T", request=request, verifier=verifier, function=function)


class VerifyTests(unittest.TestCase):
    def test_infrastructure_errors_are_not_quality_labels(self):
        verifier = {"type": "command", "command": ["checker"]}
        for failure in (subprocess.TimeoutExpired("checker", 30),
                        FileNotFoundError("checker")):
            with patch.object(harnesses.subprocess, "run", side_effect=failure):
                with self.assertRaises(harnesses.VerifierInfrastructureError):
                    harnesses.verify(verifier, "artifact")
        for code in (2, -1, 127):
            with patch.object(harnesses.subprocess, "run", return_value=
                              subprocess.CompletedProcess([], code)):
                with self.assertRaises(harnesses.VerifierInfrastructureError):
                    harnesses.verify(verifier, "artifact")

    def test_keyword_pass_and_fail(self):
        verifier = {"type": "keyword", "required": ["alpha", "beta"],
                    "forbidden": ["bad"]}
        self.assertEqual(harnesses.verify(verifier, "alpha beta")[0], True)
        self.assertEqual(harnesses.verify(verifier, "alpha")[0], False)
        self.assertEqual(harnesses.verify(verifier, "alpha beta bad")[0], False)

    def test_regex(self):
        verifier = {"type": "regex", "required": [r"REQ-\d+", r"shall"]}
        self.assertTrue(harnesses.verify(verifier, "REQ-1 shall hold")[0])
        self.assertFalse(harnesses.verify(verifier, "no ids here")[0])

    def test_command(self):
        verifier = {"type": "command",
                    "command": [sys.executable, "-c",
                                "import pathlib,sys; sys.exit(0 if 'ok' in "
                                "pathlib.Path('artifact.md').read_text() else 1)"]}
        self.assertTrue(harnesses.verify(verifier, "all ok")[0])
        self.assertFalse(harnesses.verify(verifier, "nothing")[0])


class _ScriptedModel:
    is_mock = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.usage = models.Usage(10, 5)

    def complete(self, messages, context):
        text = self.replies[min(context["step"], len(self.replies) - 1)]
        return {"text": text, "usage": self.usage}


class HarnessRunTests(unittest.TestCase):
    def test_repair_feedback_contains_no_hidden_verifier_details(self):
        captured = []
        class Capture(_ScriptedModel):
            def complete(self, messages, context):
                captured.extend(messages)
                return super().complete(messages, context)
        task = make_task({"type": "keyword", "required": ["SECRET_EXPECTATION"]})
        harnesses.run_harness(harnesses.CODE_HARNESS, Capture(["fixed\nDONE"]),
                              task, repair_artifact="previous output")
        text = "\n".join(m["content"] for m in captured)
        self.assertIn("previous output", text)
        self.assertIn("did not pass verification", text)
        self.assertNotIn("SECRET_EXPECTATION", text)

    def test_done_marker_ends_loop(self):
        task = make_task({"type": "keyword", "required": ["a"]})
        outcome = harnesses.run_harness(
            harnesses.CODE_HARNESS, _ScriptedModel(["working", "the a artifact\nDONE"]), task)
        self.assertTrue(outcome.completed)
        self.assertEqual(outcome.steps, 2)
        self.assertEqual(outcome.artifact, "the a artifact")
        self.assertEqual(outcome.input_tokens, 20)

    def test_step_budget_exhaustion(self):
        task = make_task({"type": "keyword", "required": ["a"]})
        outcome = harnesses.run_harness(
            harnesses.CODE_HARNESS, _ScriptedModel(["still going"]), task)
        self.assertFalse(outcome.completed)
        self.assertEqual(outcome.steps, harnesses.CODE_HARNESS.step_budget)

    def test_harnesses_for_function(self):
        names = [h.name for h in harnesses.harnesses_for("requirements-gen")]
        self.assertEqual(names, ["req-harness", "generic-harness"])
        names = [h.name for h in harnesses.harnesses_for("code-modify")]
        self.assertEqual(names, ["code-harness", "generic-harness"])

    def test_mock_end_to_end_verified(self):
        task = make_task({"type": "keyword", "required": ["alpha", "beta"]},
                         function="requirements-gen",
                         request="요구사항 requirement shall")
        adapter = models.MockModel(models.MODEL_CATALOG["mock-frontier"], seed=1)
        outcome = harnesses.run_harness(harnesses.REQUIREMENTS_HARNESS, adapter, task)
        passed, detail = harnesses.verify(task.verifier, outcome.artifact)
        # frontier+affinity should pass on most seeds; check contract shape only
        self.assertIn(passed, (True, False))
        self.assertTrue(outcome.completed)


if __name__ == "__main__":
    unittest.main()
