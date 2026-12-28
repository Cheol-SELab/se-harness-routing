import json
import tempfile
import unittest
from pathlib import Path

import tasks


SAMPLE = Path(__file__).parent / "tasks" / "sample-tasks.jsonl"


def task_json(**overrides):
    record = {"task_id": "T-1", "request": "fix the code",
              "verifier": {"type": "keyword", "required": ["x"]}}
    record.update(overrides)
    return record


class TaskTests(unittest.TestCase):
    def test_load_sample_tasks(self):
        loaded = tasks.load_tasks(SAMPLE)
        self.assertEqual(len(loaded), 10)
        self.assertEqual(loaded[0].task_id, "R-001")
        self.assertEqual(loaded[0].downstream, "C-001")
        self.assertIsNone(loaded[-1].function)

    def test_rejects_missing_request(self):
        with self.assertRaises(ValueError):
            tasks.parse_task({"task_id": "T", "verifier": {"type": "keyword", "required": ["x"]}}, "t")

    def test_rejects_unknown_function(self):
        with self.assertRaises(ValueError):
            tasks.parse_task(task_json(function="fly"), "t")

    def test_rejects_unknown_verifier(self):
        with self.assertRaises(ValueError):
            tasks.parse_task(task_json(verifier={"type": "magic"}), "t")

    def test_rejects_empty_required(self):
        with self.assertRaises(ValueError):
            tasks.parse_task(task_json(verifier={"type": "keyword", "required": []}), "t")

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dup.jsonl"
            path.write_text(json.dumps(task_json()) + "\n" + json.dumps(task_json()),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                tasks.load_tasks(path)

    def test_rejects_unknown_downstream(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            path.write_text(json.dumps(task_json(downstream="NOPE")), encoding="utf-8")
            with self.assertRaises(ValueError):
                tasks.load_tasks(path)

    def test_roundtrip(self):
        loaded = tasks.load_tasks(SAMPLE)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rt.jsonl"
            tasks.save_tasks(loaded, path)
            again = tasks.load_tasks(path)
        self.assertEqual([t.task_id for t in loaded], [t.task_id for t in again])
        self.assertEqual(loaded[0].verifier, again[0].verifier)


if __name__ == "__main__":
    unittest.main()
