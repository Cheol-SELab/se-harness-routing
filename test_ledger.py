import json
import tempfile
import unittest
from pathlib import Path

import ledger


def record(**overrides):
    base = {
        "schema_version": ledger.SCHEMA_VERSION,
        "run_id": "r1", "task_id": "T-1", "attempt": 1,
        "function_true": "code-modify", "function_pred": "code-modify",
        "classifier_confidence": 0.8,
        "model": "mock-cheap", "harness": "code-harness",
        "provider": "mock", "adapter_kind": "mock", "simulated": True,
        "seed": 1, "steps": 3, "input_tokens": 100, "output_tokens": 50,
        "cost_usd": 0.001, "wall_time_sec": 0.01, "completed": True,
        "verified": True, "verifier_detail": "missing=[]",
        "escalated_from": None, "downstream_rework_usd": 1.0,
    }
    base.update(overrides)
    return base


class LedgerTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            ledger.append_record(path, record())
            ledger.append_record(path, record(attempt=2, verified=False))
            loaded = ledger.load_ledger(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[1]["attempt"], 2)

    def test_missing_field_rejected(self):
        bad = record()
        del bad["model"]
        with self.assertRaises(ValueError):
            ledger.validate_record(bad)

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            ledger.validate_record(record(extra=1))

    def test_artifact_field_optional(self):
        # Records without "artifact" (pre-persistence ledgers) still validate.
        ledger.validate_record(record())
        # String path and None are both accepted.
        ledger.validate_record(record(artifact="artifacts/T-1/m_h_a1.sysml"))
        ledger.validate_record(record(artifact=None))
        # Wrong type is rejected.
        with self.assertRaises(ValueError):
            ledger.validate_record(record(artifact=123))

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            ledger.validate_record(record(steps=-1))

    def test_noninteger_count_rejected(self):
        with self.assertRaises(ValueError):
            ledger.validate_record(record(input_tokens=1.5))

    def test_confidence_bounds(self):
        with self.assertRaises(ValueError):
            ledger.validate_record(record(classifier_confidence=1.5))

    def test_load_rejects_malformed_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            ledger.append_record(path, record())
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"task_id": "x"}) + "\n")
            with self.assertRaises(ValueError):
                ledger.load_ledger(path)


if __name__ == "__main__":
    unittest.main()
