"""Function-specific harnesses and verifiers for SE-Harness-Routing.

A harness owns the prompt template, tool list, context policy and step budget
for one AI function, and drives the done-marker loop: the model replies with
free text per step and finishes by ending its reply with a line containing
only "DONE". The final reply body (without the marker) is the artifact.

Verifiers:
  keyword  - artifact must contain every required substring and no forbidden one
  regex    - artifact must match every required pattern
  command  - artifact is written to artifact.md in a fresh temp dir and the
             configured command must exit 0 (real test execution; not emulated)
"""

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


DONE_MARKER = "DONE"


class VerifierInfrastructureError(RuntimeError):
    """No output-quality label can be assigned to this attempt."""


def verify(verifier, artifact):
    """Return (passed, detail). passed is bool; detail explains failures."""
    kind = verifier["type"]
    if kind == "keyword":
        missing = [p for p in verifier.get("required", []) if p not in artifact]
        present = [p for p in verifier.get("forbidden", []) if p in artifact]
        return (not missing and not present,
                f"missing={missing} forbidden={present}")
    if kind == "regex":
        missing = [p for p in verifier.get("required", []) if not re.search(p, artifact)]
        return not missing, f"unmatched={missing}"
    if kind == "command":
        timeout = verifier.get("timeout_sec", 30)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "artifact.md").write_text(artifact, encoding="utf-8")
            try:
                result = subprocess.run(verifier["command"], cwd=directory,
                                        capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise VerifierInfrastructureError(f"verifier timeout>{timeout}s") from None
            except OSError as error:
                raise VerifierInfrastructureError(
                    f"verifier launch failed: {type(error).__name__}") from error
            if result.returncode not in (0, 1):
                raise VerifierInfrastructureError(f"verifier exit={result.returncode}")
            return result.returncode == 0, f"exit={result.returncode}"
    raise ValueError(f"unknown verifier type {kind!r}")


@dataclass(frozen=True)
class Harness:
    name: str
    function: str                  # None = generic baseline
    step_budget: int
    tools: tuple
    system_template: str
    affinity: dict = field(default_factory=dict)   # function -> mock competence bonus
    context_kind: str = None                       # opt-in experimental context


REQUIREMENTS_HARNESS = Harness(
    name="req-harness", function="requirements-gen", step_budget=6,
    tools=("structure-check", "trace-check"),
    system_template=(
        "You generate structured system requirements. Every requirement uses a "
        "'shall' statement, carries an ID, and links to its source. Check for "
        "duplicates and contradictions before finishing. End the final artifact "
        "with a line containing only DONE."),
    affinity={"requirements-gen": 0.15},
)

CODE_HARNESS = Harness(
    name="code-harness", function="code-modify", step_budget=8,
    tools=("editor", "shell", "test-run"),
    system_template=(
        "You modify code to satisfy the task. Run the provided checks before "
        "finishing; never delete or bypass tests. End the final artifact with a "
        "line containing only DONE."),
    affinity={"code-modify": 0.15},
)

GENERIC_HARNESS = Harness(
    name="generic-harness", function=None, step_budget=10,
    tools=("editor", "shell"),
    system_template=(
        "Complete the following engineering task. End the final artifact with a "
        "line containing only DONE."),
    affinity={},
)

SYNTAX_HARNESS = Harness(
    name='sysml-syntax-harness-v1',function='requirements-gen',step_budget=1,
    tools=(),context_kind='sysml-syntax-v1',
    system_template=('Translate the supplied description into SysML v2. '
        'Preserve all requested semantics and identifiers. Output only the complete model, '
        'without explanatory prose or Markdown fences. Do not add unrequested elements. '
        'End with a line containing only DONE.'),
)


def harnesses_for(function):
    """Candidate harnesses for a routed function: specialized + generic baseline."""
    specialized = {"requirements-gen": REQUIREMENTS_HARNESS,
                   "code-modify": CODE_HARNESS}.get(function)
    candidates = [h for h in (specialized, GENERIC_HARNESS) if h is not None]
    if not candidates:
        candidates = [GENERIC_HARNESS]
    return candidates


def _strip_done(text):
    lines = text.rstrip().splitlines()
    if lines and lines[-1].strip() == DONE_MARKER:
        return "\n".join(lines[:-1]).strip(), True
    return text.strip(), False


@dataclass
class RunOutcome:
    artifact: str
    steps: int
    input_tokens: int
    output_tokens: int
    completed: bool        # model emitted DONE before the step budget ran out


def run_harness(harness, model, task, context_extra=None, repair_artifact=None,
                repair_feedback=None):
    messages = [{"role": "system", "content": harness.system_template}]
    if harness.context_kind is not None:
        if harness.context_kind != 'sysml-syntax-v1':
            raise ValueError('unknown experimental context kind')
        import syntax_context
        guidance=syntax_context.render(task.request)
        if guidance: messages.append({'role':'system','content':guidance})
    verifier = task.verifier
    context = {
        "task_id": task.task_id,
        "harness_name": harness.name,
        "budget": harness.step_budget,
        "affinity": harness.affinity.get(task.function or "", 0.0),
        "required": verifier.get("required", []) if verifier["type"] == "keyword" else [],
        "forbidden": verifier.get("forbidden", []) if verifier["type"] == "keyword" else [],
    }
    if context_extra:
        context.update(context_extra)
    input_tokens = output_tokens = 0
    artifact = ""
    for step in range(harness.step_budget):
        context["step"] = step
        if step == 0:
            messages.append({"role": "user", "content": task.request})
            if repair_artifact is not None:
                messages.append({"role": "assistant", "content": repair_artifact})
                messages.append({"role": "user", "content": (
                    "The previous artifact did not pass verification. Review it "
                    "against the original request and produce a corrected complete "
                    "artifact. Do not change the requested interface or invent "
                    "requirements. End with a line containing only DONE.")})
                if repair_feedback:
                    messages.append({"role": "user", "content": repair_feedback})
        else:
            messages.append({"role": "user", "content": "Continue."})
        response = model.complete(messages, context)
        text, done = _strip_done(response["text"])
        usage = response["usage"]
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        messages.append({"role": "assistant", "content": response["text"]})
        artifact = text
        if done:
            return RunOutcome(artifact=artifact, steps=step + 1,
                              input_tokens=input_tokens, output_tokens=output_tokens,
                              completed=True)
    return RunOutcome(artifact=artifact, steps=harness.step_budget,
                      input_tokens=input_tokens, output_tokens=output_tokens,
                      completed=False)
