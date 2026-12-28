"""Batch runner for SE-Harness-Routing.

Pipeline per task: tier-1 classify -> tier-2 select (model, harness) ->
harness execution -> verification -> optional single escalation on failure ->
ledger append -> policy update. Output goes to a new directory only; existing
paths are refused so runs can never overwrite earlier evidence.

    python -B runner.py --tasks tasks/sample-tasks.jsonl --adapter mock \
        --seed 1 --output results/run-001
"""

import argparse
import re
import sys
import time
import uuid
from pathlib import Path

import classifier as classifier_mod
import harnesses
import ledger
import models
import policy as policy_mod
import tasks as tasks_mod


class BudgetExceeded(Exception):
    pass


def _artifact_relpath(outdir, task_id, spec, harness, attempt, artifact_text):
    """Persist the attempt's artifact under outdir/artifacts/ and return the
    run-relative path (or None for an empty artifact). The directory name is
    sanitized for Windows path safety; the ledger keeps the true task_id."""
    if not artifact_text:
        return None
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", task_id)
    path = (outdir / "artifacts" / safe
            / f"{spec.name}_{harness.name}_a{attempt}.sysml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(artifact_text, encoding="utf-8", newline="\n")
    return path.relative_to(outdir).as_posix()


def _run_attempt(task, spec, harness, adapter_kind, seed, attempt,
                 escalated_from, function, confidence, run_id,
                 ledger_path, fn_policy, outdir, repair_artifact=None,
                 repair_feedback=None, feedback_time_sec=0.0):
    adapter = models.make_adapter(spec, adapter_kind, seed=seed)
    started = time.monotonic()
    outcome = harnesses.run_harness(
        harness, adapter, task,
        context_extra={"affinity": harness.affinity.get(function, 0.0)},
        repair_artifact=repair_artifact, repair_feedback=repair_feedback)
    elapsed = time.monotonic() - started
    verification_started = time.monotonic()
    infrastructure_error = None
    try:
        verified, detail = (harnesses.verify(task.verifier, outcome.artifact)
                            if outcome.artifact else (False, "empty artifact"))
    except harnesses.VerifierInfrastructureError as error:
        infrastructure_error = error
        verified, detail = None, str(error)
    verification_elapsed = time.monotonic() - verification_started
    attempt_elapsed = time.monotonic() - started
    artifact_rel = _artifact_relpath(outdir, task.task_id, spec, harness,
                                    attempt, outcome.artifact)
    cost = models.cost_usd(spec, models.Usage(outcome.input_tokens,
                                              outcome.output_tokens))
    ledger.append_record(ledger_path, {
        "schema_version": ledger.SCHEMA_VERSION,
        "run_id": run_id,
        "task_id": task.task_id,
        "attempt": attempt,
        "function_true": task.function,
        "function_pred": function,
        "classifier_confidence": confidence,
        "model": spec.name,
        "harness": harness.name,
        "provider": spec.provider,
        "adapter_kind": adapter_kind,
        "simulated": adapter.is_mock,
        "seed": seed,
        "steps": outcome.steps,
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "cost_usd": cost,
        "wall_time_sec": elapsed,
        "verification_time_sec": verification_elapsed,
        "attempt_time_sec": attempt_elapsed,
        "feedback_time_sec": feedback_time_sec,
        "completed": outcome.completed,
        "verified": verified,
        "verifier_detail": detail,
        "escalated_from": escalated_from,
        "downstream_rework_usd": fn_policy.downstream_rework_usd,
        "artifact": artifact_rel,
        "retry_kind": "repair" if repair_artifact is not None else (
            "escalation" if escalated_from else "initial"),
    })
    if infrastructure_error is not None:
        raise infrastructure_error
    fn_policy.update(spec, harness, success=bool(verified), cost=cost)
    return cost, bool(verified), outcome.artifact


def run_batch(task_list, adapter_kind, policies, outdir, seed=None,
              model_pool=None, classifier=None, escalate=True,
              factorial=False, reps=1, budget_usd=None, harness_names=None,
              repair_on_failure=False, repair_feedback_factory=None):
    """factorial=True runs every (model, harness) candidate reps times per
    task (label collection; no routing or escalation). Otherwise the tier-2
    policy selects one candidate per task. ``harness_names`` optionally
    limits candidates to the named harnesses (controlled experiments)."""
    if repair_on_failure and (factorial or not escalate):
        raise ValueError("repair requires routed mode with retries enabled")
    if repair_feedback_factory is not None and not repair_on_failure:
        raise ValueError("repair feedback requires repair_on_failure")
    outdir = Path(outdir)
    if outdir.exists():
        raise FileExistsError(f"output path must be new: {outdir}")
    outdir.mkdir(parents=True)
    ledger_path = outdir / "ledger.jsonl"
    classifier = classifier or classifier_mod.HeuristicClassifier()
    pool = model_pool if model_pool is not None else models.default_pool(adapter_kind)
    allowed_harnesses = set(harness_names) if harness_names is not None else None
    run_id = uuid.uuid4().hex[:12]
    spent = 0.0

    for task in task_list:
        function, confidence = classifier.classify(task)
        fn_policy = policies[function]
        candidates = [(spec, h) for spec in pool
                      for h in harnesses.harnesses_for(function)
                      if allowed_harnesses is None or h.name in allowed_harnesses]
        if not candidates:
            raise ValueError(
                f"no (model, harness) candidates for task {task.task_id!r} "
                f"as {function!r} — check the pool, harness filter and "
                "tier-1 classification")
        if factorial:
            for spec, harness in candidates:
                for rep in range(1, reps + 1):
                    if budget_usd is not None and spent >= budget_usd:
                        policy_mod.save_policies(policies, outdir / "policy.json")
                        raise BudgetExceeded(
                            f"budget {budget_usd} USD reached after {spent:.4f} USD")
                    spent += _run_attempt(task, spec, harness, adapter_kind,
                                          seed, rep, None, function, confidence,
                                          run_id, ledger_path, fn_policy,
                                          outdir)[0]
            continue
        model_spec, harness = fn_policy.select(candidates)
        attempt, escalated_from = 1, None
        repair_artifact = None
        repair_feedback, feedback_time_sec = None, 0.0
        current = (model_spec, harness)
        while True:
            if budget_usd is not None and spent >= budget_usd:
                policy_mod.save_policies(policies, outdir / "policy.json")
                raise BudgetExceeded(
                    f"budget {budget_usd} USD reached after {spent:.4f} USD")
            spec, harness = current
            cost, verified, artifact = _run_attempt(task, spec, harness, adapter_kind,
                                           seed, attempt, escalated_from,
                                           function, confidence, run_id,
                                           ledger_path, fn_policy, outdir,
                                           repair_artifact=repair_artifact,
                                           repair_feedback=repair_feedback,
                                           feedback_time_sec=feedback_time_sec)
            spent += cost
            if verified or not escalate or attempt >= 2:
                break
            if repair_on_failure:
                repair_artifact = artifact
                if repair_feedback_factory is not None:
                    feedback_started = time.monotonic()
                    repair_feedback = repair_feedback_factory(task, artifact)
                    feedback_time_sec = time.monotonic() - feedback_started
                attempt += 1
                continue
            current_p = fn_policy.estimate(spec, harness).p_success
            nxt = fn_policy.escalation_candidate(spec, current_p, candidates)
            if nxt is None or attempt >= 2:
                break
            escalated_from = spec.name
            current = nxt
            attempt += 1
    policy_mod.save_policies(policies, outdir / "policy.json")
    return ledger_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", required=True, help="task set JSONL")
    parser.add_argument("--adapter", choices=("mock", "real"), default="mock")
    parser.add_argument("--seed", type=int, default=None,
                        help="mock determinism seed")
    parser.add_argument("--output", required=True,
                        help="new output directory (must not exist)")
    parser.add_argument("--models", default=None,
                        help="comma-separated catalog names; default is the adapter pool")
    parser.add_argument("--policy-in", default=None,
                        help="warm-start policies from a previous policy.json")
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N tasks")
    parser.add_argument("--factorial", action="store_true",
                        help="label collection: every model x harness x task, --reps times")
    parser.add_argument("--reps", type=int, default=1,
                        help="repetitions per cell in --factorial mode")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="abort the batch once cumulative cost reaches this cap")
    parser.add_argument("--env-file", default=str(Path(__file__).parent / ".env"),
                        help="dotenv file with API keys (never logged or committed)")
    parser.add_argument("--no-escalate", action="store_true")
    parser.add_argument("--repair-on-failure", action="store_true",
                        help="replace escalation with one same-model repair using pass/fail feedback")
    parser.add_argument("--lsp-repair-feedback", action="store_true",
                        help="with repair, supply public LSP diagnostics for supported tasks")
    parser.add_argument("--harnesses", default=None,
                        help="comma-separated harness names; limits candidates "
                             "(controlled experiments)")
    args = parser.parse_args(argv)
    if args.lsp_repair_feedback and not args.repair_on_failure:
        parser.error("--lsp-repair-feedback requires --repair-on-failure")
    feedback_factory = None
    if args.lsp_repair_feedback:
        from lsp_feedback import for_task
        feedback_factory = for_task

    if args.adapter == "real":
        models.load_dotenv(args.env_file)
    task_list = tasks_mod.load_tasks(args.tasks)
    if args.limit is not None:
        task_list = task_list[: args.limit]
    policies = policy_mod.default_policy_set()
    if args.policy_in:
        policies.update(policy_mod.load_policies(args.policy_in))
    pool = ([models.MODEL_CATALOG[name] for name in args.models.split(",")]
            if args.models else None)
    try:
        ledger_path = run_batch(task_list, args.adapter, policies, args.output,
                                seed=args.seed, model_pool=pool,
                                escalate=not args.no_escalate,
                                factorial=args.factorial, reps=args.reps,
                                budget_usd=args.budget_usd,
                                repair_on_failure=args.repair_on_failure,
                                repair_feedback_factory=feedback_factory,
                                harness_names=(args.harnesses.split(",")
                                               if args.harnesses else None))
    except (BudgetExceeded, harnesses.VerifierInfrastructureError) as error:
        print(f"run stopped early: {error}", file=sys.stderr)
        print(f"partial ledger: {args.output}/ledger.jsonl")
        return 2
    print(f"run complete: {ledger_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
