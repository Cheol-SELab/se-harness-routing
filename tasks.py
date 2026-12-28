"""Task set schema and JSONL I/O for SE-Harness-Routing.

Phase-1 scope covers two AI functions: requirements generation
("requirements-gen") and code modification ("code-modify"). Task records are
line-delimited JSON; see DESIGN.md for the authoritative contract.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path


FUNCTIONS = ("requirements-gen", "code-modify")
VERIFIER_TYPES = ("keyword", "regex", "command")
TASK_FIELDS = {"task_id", "function", "request", "verifier", "downstream", "context"}


@dataclass
class Task:
    task_id: str
    request: str
    verifier: dict
    function: str = None
    downstream: str = None
    context: dict = field(default_factory=dict)


def parse_task(raw, source):
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: task must be a JSON object")
    unknown = set(raw) - TASK_FIELDS
    if unknown:
        raise ValueError(f"{source}: unknown fields {sorted(unknown)}")
    task_id = raw.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"{source}: task_id must be a nonempty string")
    request = raw.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ValueError(f"{source}: request must be a nonempty string")
    function = raw.get("function")
    if function is not None and function not in FUNCTIONS:
        raise ValueError(f"{source}: function must be one of {FUNCTIONS}")
    verifier = raw.get("verifier")
    _validate_verifier(verifier, source)
    downstream = raw.get("downstream")
    if downstream is not None and not isinstance(downstream, str):
        raise ValueError(f"{source}: downstream must be a task_id string")
    context = raw.get("context", {})
    if not isinstance(context, dict):
        raise ValueError(f"{source}: context must be an object")
    return Task(task_id=task_id, request=request, verifier=verifier,
                function=function, downstream=downstream, context=context)


def _validate_verifier(verifier, source):
    if not isinstance(verifier, dict):
        raise ValueError(f"{source}: verifier must be an object")
    kind = verifier.get("type")
    if kind not in VERIFIER_TYPES:
        raise ValueError(f"{source}: verifier.type must be one of {VERIFIER_TYPES}")
    if kind in ("keyword", "regex"):
        required = verifier.get("required", [])
        forbidden = verifier.get("forbidden", [])
        if not isinstance(required, list) or not all(isinstance(p, str) for p in required):
            raise ValueError(f"{source}: verifier.required must be a list of strings")
        if not isinstance(forbidden, list) or not all(isinstance(p, str) for p in forbidden):
            raise ValueError(f"{source}: verifier.forbidden must be a list of strings")
        if not required:
            raise ValueError(f"{source}: verifier.required must be nonempty")
    if kind == "command":
        command = verifier.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
            raise ValueError(f"{source}: verifier.command must be a nonempty list of strings")
        timeout = verifier.get("timeout_sec", 30)
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"{source}: verifier.timeout_sec must be positive")


def load_tasks(path):
    tasks = []
    seen = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        source = f"{path}:{line_no}"
        try:
            task = parse_task(json.loads(line), source)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source}: invalid JSON: {error}") from error
        if task.task_id in seen:
            raise ValueError(f"{source}: duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)
        tasks.append(task)
    ids = {t.task_id for t in tasks}
    for task in tasks:
        if task.downstream is not None and task.downstream not in ids:
            raise ValueError(f"{path}: task {task.task_id} references unknown downstream {task.downstream}")
    return tasks


def dump_task(task):
    record = {"task_id": task.task_id, "request": task.request, "verifier": task.verifier}
    if task.function is not None:
        record["function"] = task.function
    if task.downstream is not None:
        record["downstream"] = task.downstream
    if task.context:
        record["context"] = task.context
    return record


def save_tasks(tasks, path):
    lines = [json.dumps(dump_task(t), ensure_ascii=False, sort_keys=True) for t in tasks]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
