"""Run ledger for SE-Harness-Routing.

Each attempt appends one JSON object per line. Records are validated on write
and on read; malformed lines abort loading rather than being skipped, so a
corrupt ledger can never silently change an analysis.
"""

import json
import math
from pathlib import Path


SCHEMA_VERSION = "run-ledger-v1"

REQUIRED_FIELDS = {
    "schema_version": str,
    "run_id": str,
    "task_id": str,
    "attempt": int,
    "function_true": (str, type(None)),
    "function_pred": str,
    "classifier_confidence": (int, float),
    "model": str,
    "harness": str,
    "provider": str,
    "adapter_kind": str,
    "simulated": bool,
    "seed": (int, type(None)),
    "steps": int,
    "input_tokens": int,
    "output_tokens": int,
    "cost_usd": (int, float),
    "wall_time_sec": (int, float),
    "completed": bool,
    "verified": (bool, type(None)),
    "verifier_detail": (str, type(None)),
    "escalated_from": (str, type(None)),
    "downstream_rework_usd": (int, float),
}

# Present since the artifact-persistence change (2026-10-19); older records
# simply lack them. "artifact" is the run-relative path of the saved model
# output, or None when the attempt produced no artifact.
OPTIONAL_FIELDS = {"artifact": (str, type(None)),
                   "retry_kind": str,
                   "verification_time_sec": (int, float),
                   "feedback_time_sec": (int, float),
                   "attempt_time_sec": (int, float)}

NONNEGATIVE_FIELDS = ("attempt", "steps", "input_tokens", "output_tokens",
                      "cost_usd", "wall_time_sec", "downstream_rework_usd")
COUNT_FIELDS = ("attempt", "steps", "input_tokens", "output_tokens")


def validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("ledger record must be a JSON object")
    unknown = set(record) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        raise ValueError(f"ledger record has unknown fields {sorted(unknown)}")
    missing = set(REQUIRED_FIELDS) - set(record)
    if missing:
        raise ValueError(f"ledger record missing fields {sorted(missing)}")
    for field, types in REQUIRED_FIELDS.items():
        if not isinstance(record[field], types):
            raise ValueError(f"ledger field {field} has wrong type")
    for field, types in OPTIONAL_FIELDS.items():
        if field in record and not isinstance(record[field], types):
            raise ValueError(f"ledger field {field} has wrong type")
    if "retry_kind" in record and record["retry_kind"] not in (
            "initial", "escalation", "repair"):
        raise ValueError("invalid retry_kind")
    for field in ("wall_time_sec", "verification_time_sec", "attempt_time_sec", "feedback_time_sec"):
        if field in record:
            value = record[field]
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"ledger field {field} must be finite and nonnegative")
    if ("attempt_time_sec" in record and "verification_time_sec" in record
            and record["attempt_time_sec"] + 1e-9
            < record["wall_time_sec"] + record["verification_time_sec"]):
        raise ValueError("attempt_time_sec must include inference and verification")
    for field in NONNEGATIVE_FIELDS:
        if record[field] is not None and record[field] < 0:
            raise ValueError(f"ledger field {field} must be nonnegative")
    for field in COUNT_FIELDS:
        value = record[field]
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"ledger field {field} must be an integer")
    if not 0.0 <= record["classifier_confidence"] <= 1.0:
        raise ValueError("classifier_confidence must be in [0,1]")


def append_record(path, record):
    validate_record(record)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_ledger(path):
    records = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        try:
            validate_record(record)
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: {error}") from error
        records.append(record)
    return records
