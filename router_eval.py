"""Offline router evaluation (phase 3a) for SE-Harness-Routing.

Replays routing policies against the empirical outcomes recorded in a
factorial ledger: for every task the ledger holds the observed (verified,
cost) draws of every (model, harness) cell, so any policy over those cells
can be simulated by Monte Carlo without spending API budget.

Policy families:
- static:<model>|<harness> — one fixed pair (includes the single-model
  baselines; a tier-2 policy is task-blind, so its selection is one of
  these, chosen by the lifecycle objective).
- tier2 — the warm FunctionPolicy selection (in-sample posteriors) or
  leave-one-task-out (LOTO) posteriors, i.e. what the prototype would pick.
- escalate:<pair> — tier-2 with the harness-design §3 escalation: run the
  seed pair, and on failure retry once with the policy's escalation
  candidate (strictly higher tier, posterior at least the failed pair's).
- oracle-task — per-task best pair; upper bound, not a runnable policy.

Selection-space ablations: --restrict-harness limits the candidate pairs
to one harness to measure the value of joint (model x harness) selection.

All numbers from this module are replay estimates over at most 3 observed
repetitions per cell; they inherit the ledger's caveats and do not create
new empirical evidence beyond what the ledger records.

    python -B reproduce.py --heavy
"""

import argparse
import copy
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import harnesses as harnesses_mod
import ledger as ledger_mod
import models as models_mod
import policy as policy_mod


def load_outcomes(records):
    """{task_id: {(model, harness): [(verified, cost), ...]}} from a
    factorial ledger."""
    outcomes = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = (record["model"], record["harness"])
        outcomes[record["task_id"]][key].append(
            (bool(record["verified"]), record["cost_usd"]))
    return {task: dict(cells) for task, cells in outcomes.items()}


def candidate_pairs(records, function, restrict_harness=None):
    """(ModelSpec, Harness) pairs present in the ledger, catalog order."""
    seen = {(r["model"], r["harness"]) for r in records}
    pairs = []
    for spec in models_mod.MODEL_CATALOG.values():
        for harness in harnesses_mod.harnesses_for(function):
            if (spec.name, harness.name) in seen and (
                    restrict_harness is None or harness.name == restrict_harness):
                pairs.append((spec, harness))
    return pairs


def rebuild_policy(records, function, exclude_task=None, tau=None, rework=None):
    """FunctionPolicy with Beta counts and mean cost rebuilt from ledger
    records (optionally excluding one task for leave-one-task-out)."""
    tau = tau if tau is not None else policy_mod.DEFAULT_TAU.get(function, 0.5)
    rework = (rework if rework is not None
              else policy_mod.DEFAULT_REWORK.get(function, 1.0))
    fn = policy_mod.FunctionPolicy(function, tau=tau,
                                    downstream_rework_usd=rework)
    grouped = defaultdict(list)
    for record in records:
        if record["task_id"] == exclude_task:
            continue
        grouped[(record["model"], record["harness"])].append(record)
    for (model, harness), rows in grouped.items():
        spec = models_mod.MODEL_CATALOG[model]
        hrn = next(h for h in harnesses_mod.harnesses_for(function)
                   if h.name == harness)
        est = fn.estimates.setdefault(f"{model}|{harness}",
                                      policy_mod.Estimate())
        est.alpha += sum(1 for r in rows if r["verified"])
        est.beta += sum(1 for r in rows if not r["verified"])
        est.cost_ema = statistics.mean(r["cost_usd"] for r in rows)
        est.n = len(rows)
    return fn


def _draw(outcomes, task, pair, rng):
    """One uniform draw of the cell's observed outcomes; None if absent.
    ``pair`` may be (ModelSpec, Harness) or a (model, harness) name tuple."""
    key = (pair[0].name, pair[1].name) if hasattr(pair[0], "name") else pair
    cell = outcomes.get(task, {}).get(key)
    return cell[rng.randrange(len(cell))] if cell else None


def replay_static(pair, outcomes, tasks, rng, fn_policy=None):
    results = []
    for task in tasks:
        draw = _draw(outcomes, task, pair, rng)
        if draw is None:
            continue
        results.append((draw[0], draw[1]))
    return results


def replay_tier2(fn_policy, outcomes, tasks, rng, pairs, loto_records=None):
    """Tier-2 selection (task-blind): one pair chosen from the policy; with
    LOTO the choice is re-made per task from posteriors excluding it."""
    results = []
    for task in tasks:
        if loto_records is not None:
            task_fn = rebuild_policy(loto_records, fn_policy.function,
                                     exclude_task=task, tau=fn_policy.tau,
                                     rework=fn_policy.downstream_rework_usd)
            pair = task_fn.select(pairs)
        else:
            pair = fn_policy.select(pairs)
        draw = _draw(outcomes, task, pair, rng)
        if draw is not None:
            results.append(draw)
    return results


def replay_escalate(fn_policy, seed_pair, outcomes, tasks, rng, pairs,
                    loto_records=None):
    """Seed pair, then one escalation retry per harness-design §3."""
    results = []
    for task in tasks:
        task_fn = fn_policy
        if loto_records is not None:
            task_fn = rebuild_policy(loto_records, fn_policy.function,
                                     exclude_task=task, tau=fn_policy.tau,
                                     rework=fn_policy.downstream_rework_usd)
        draw = _draw(outcomes, task, seed_pair, rng)
        if draw is None:
            continue
        solved, cost = draw
        if not solved:
            nxt = task_fn.escalation_candidate(
                seed_pair[0], task_fn.estimate(*seed_pair).p_success, pairs)
            if nxt is not None:
                retry = _draw(outcomes, task, nxt, rng)
                if retry is not None:
                    solved, retry_cost = retry
                    cost += retry_cost
        results.append((solved, cost))
    return results


def replay_online(fn_policy, outcomes, tasks, rng, pairs):
    """Full live-policy simulation mirroring runner.py's routed mode: the
    policy updates after every attempt (harness-design §3), selection is
    re-made per task from the evolving posteriors, and on failure one
    escalation retry is chosen from the *post-update* policy. Each Monte
    Carlo repetition deep-copies the warm policy so runs are independent."""
    fn = copy.deepcopy(fn_policy)
    results = []
    for task in tasks:
        pair = fn.select(pairs)
        draw = _draw(outcomes, task, pair, rng)
        if draw is None:
            continue
        solved, cost = draw
        fn.update(pair[0], pair[1], bool(solved), cost)
        if not solved:
            current_p = fn.estimate(*pair).p_success
            nxt = fn.escalation_candidate(pair[0], current_p, pairs)
            if nxt is not None:
                retry = _draw(outcomes, task, nxt, rng)
                if retry is not None:
                    solved, retry_cost = retry
                    cost += retry_cost
                    fn.update(nxt[0], nxt[1], bool(solved), retry_cost)
        results.append((solved, cost))
    return results


def replay_oracle(outcomes, tasks, rng, pairs):
    """Per-task best pair by observed success rate, tie-break mean cost."""
    results = []
    for task in tasks:
        stats = []
        for pair in pairs:
            key = (pair[0].name, pair[1].name)
            cell = outcomes.get(task, {}).get(key)
            if not cell:
                continue
            solved = sum(1 for v, _ in cell if v) / len(cell)
            mean_cost = statistics.mean(c for _, c in cell)
            stats.append((-solved, mean_cost, pair))
        if not stats:
            continue
        pair = min(stats, key=lambda s: (s[0], s[1]))[2]
        draw = _draw(outcomes, task, pair, rng)
        results.append(draw)
    return results


def _metrics(results, budgets):
    solved = sum(1 for v, _ in results if v)
    total = sum(c for _, c in results)
    n = len(results)
    curve = []
    for budget in budgets:
        within = sum(1 for v, c in results if v and c <= budget)
        curve.append({"budget_usd": budget, "solve_rate": within / n if n else None})
    return {
        "attempts": n,
        "solve_rate": solved / n if n else None,
        "cost_usd_total": total,
        "cost_per_task": total / n if n else None,
        "cost_per_solved_usd": total / solved if solved else None,
    }, curve


def run_mc(policy_fn, outcomes, tasks, pairs, reps, mc_seed, budgets):
    """Monte Carlo over the observed repetitions; bootstrap CIs."""
    results_by_rep = []
    curves = []
    for i in range(reps):
        rng = random.Random(mc_seed + i)
        results = policy_fn(outcomes, tasks, rng, pairs)
        if not results:
            continue
        metrics, curve = _metrics(results, budgets)
        results_by_rep.append(metrics)
        curves.append(curve)
    def stat(field):
        values = [r[field] for r in results_by_rep if r[field] is not None]
        if not values:
            return None, None, None
        values.sort()
        lo = values[int(0.025 * (len(values) - 1))]
        hi = values[int(0.975 * (len(values) - 1))]
        return statistics.mean(values), lo, hi
    summary = {field: stat(field)
               for field in ("solve_rate", "cost_per_task", "cost_per_solved_usd")}
    curve_out = []
    for idx, budget in enumerate(budgets):
        values = [c[idx]["solve_rate"] for c in curves
                  if c[idx]["solve_rate"] is not None]
        curve_out.append({
            "budget_usd": budget,
            "solve_rate": statistics.mean(values) if values else None})
    return summary, curve_out


def evaluate(records, function, reps, mc_seed, tau=None, rework=None,
             loto=False, restrict_harness=None, budgets=None):
    budgets = budgets or (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    outcomes = load_outcomes(records)
    tasks = sorted(outcomes)
    pairs = candidate_pairs(records, function, restrict_harness)
    if not pairs:
        raise ValueError("no candidate pairs in ledger")
    fn = rebuild_policy(records, function, tau=tau, rework=rework)
    min_tier = min(spec.tier for spec, _ in pairs)
    seeds = [p for p in pairs if p[0].tier == min_tier]

    families = {}
    for pair in pairs:
        label = f"static:{pair[0].name}|{pair[1].name}"
        families[label] = (lambda pr: (lambda o, t, r, ps: replay_static(
            pr, o, t, r)))(pair)
    families["tier2"] = (lambda o, t, r, ps: replay_tier2(
        fn, o, t, r, ps, loto_records=records if loto else None))
    families["tier2-online"] = (lambda o, t, r, ps: replay_online(
        fn, o, t, r, ps))
    for seed_pair in seeds:
        label = f"escalate:{seed_pair[0].name}|{seed_pair[1].name}"
        families[label] = (lambda sp: (lambda o, t, r, ps: replay_escalate(
            fn, sp, o, t, r, ps, loto_records=records if loto else None)))(seed_pair)
    families["oracle-task"] = lambda o, t, r, ps: replay_oracle(o, t, r, ps)

    table = {}
    for label, policy_fn in families.items():
        summary, curve = run_mc(policy_fn, outcomes, tasks, pairs,
                                reps, mc_seed, budgets)
        table[label] = {"summary": summary, "budget_solve_curve": curve}
    return table, fn, pairs


def evaluate_cross(records, reps, mc_seed, tau=None, rework=None,
                  loto=False, budgets=None):
    """RQ1 pilot contrast on a mixed-function ledger: per-function tier-2
    policies vs a flat (function-blind, CARROT-style) router.

    The flat router is one policy trained on all generic-harness records
    regardless of function; at selection time it may only choose
    (model, generic-harness) pairs — it cannot know which specialized
    harness applies. The per-function router uses each function's warm
    policy over that function's full (model x harness) candidate set.
    Returns (table, selections) where selections maps
    family -> task -> (model, harness) of one seeded replay.
    """
    budgets = budgets or (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    outcomes = load_outcomes(records)
    tasks = sorted(outcomes)
    task_function = {r["task_id"]: (r["function_true"] or r["function_pred"])
                      for r in records}
    functions = sorted({f for f in task_function.values() if f})
    per_fn = {f: rebuild_policy([r for r in records
                                 if (r["function_true"] or r["function_pred"]) == f],
                                f, tau=tau, rework=rework)
              for f in functions}
    flat = rebuild_policy([r for r in records
                          if r["harness"] == "generic-harness"],
                          "__flat__", tau=tau, rework=rework)

    def pairs_for(task, function, generic_only):
        seen = {(r["model"], r["harness"]) for r in records
                if r["task_id"] == task}
        out = []
        for spec in models_mod.MODEL_CATALOG.values():
            for harness in harnesses_mod.harnesses_for(function):
                if (spec.name, harness.name) in seen and (
                        not generic_only or harness.name == "generic-harness"):
                    out.append((spec, harness))
        return out

    selections = {}

    def replay_family(kind):
        def run(outcomes_, tasks_, rng, pairs_unused):
            results, picked = [], {}
            for task in tasks_:
                if loto:
                    fn = (rebuild_policy([r for r in records
                                          if (r["function_true"] or r["function_pred"]) == task_function[task]
                                          and r["task_id"] != task],
                                          task_function[task], tau=tau, rework=rework)
                          if kind == "per-function" else
                          rebuild_policy([r for r in records
                                          if r["harness"] == "generic-harness"
                                          and r["task_id"] != task],
                                          "__flat__", tau=tau, rework=rework))
                else:
                    fn = (per_fn[task_function[task]]
                          if kind == "per-function" else flat)
                generic_only = kind == "flat-router"
                pair = fn.select(pairs_for(task, task_function[task],
                                           generic_only))
                picked[task] = (pair[0].name, pair[1].name)
                draw = _draw(outcomes_, task, pair, rng)
                if draw is not None:
                    results.append(draw)
            selections[kind] = picked
            return results
        return run

    families = {
        "flat-router": replay_family("flat-router"),
        "per-function": replay_family("per-function"),
        "oracle-task": lambda o, t, r, ps: replay_oracle(o, t, r, ps),
    }
    table = {}
    for label, policy_fn in families.items():
        pairs_all = candidate_pairs(records, functions[0])
        summary, curve = run_mc(policy_fn, outcomes, tasks, pairs_all,
                                reps, mc_seed, budgets)
        table[label] = {"summary": summary, "budget_solve_curve": curve}
    return table, selections


def _fmt(value):
    if value is None:
        return "n/a"
    mean, lo, hi = value
    return f"{mean:.4f} [{lo:.4f},{hi:.4f}]"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ledger", required=True,
                        help="ledger.jsonl (comma-separated paths are merged)")
    parser.add_argument("--function", default=None,
                        help="function to evaluate (default: the ledger's)")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--mc-seed", type=int, default=1)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--rework", type=float, default=None)
    parser.add_argument("--loto", action="store_true",
                        help="leave-one-task-out posteriors for tier2/escalate")
    parser.add_argument("--restrict-harness", default=None,
                        help="limit candidate pairs to one harness (ablation)")
    parser.add_argument("--cross-function", action="store_true",
                        help="RQ1 contrast: per-function policies vs a flat "
                             "router on a mixed-function ledger")
    parser.add_argument("--json", default=None, help="new JSON output path")
    args = parser.parse_args(argv)

    records = []
    for path in args.ledger.split(","):
        records.extend(ledger_mod.load_ledger(path))
    if args.cross_function:
        table, selections = evaluate_cross(records, args.reps, args.mc_seed,
                                           tau=args.tau, rework=args.rework,
                                           loto=args.loto)
        print("cross-function selection (one seeded replay):")
        for family, picked in sorted(selections.items()):
            by_pair = defaultdict(list)
            for task, pair in picked.items():
                by_pair[pair].append(task)
            for pair, task_list in sorted(by_pair.items()):
                print(f"  {family}: {pair[0]}|{pair[1]} -> {len(task_list)} tasks")
        print("policy,solve_rate [95% CI],cost_per_task,cost_per_solved")
        order = sorted(table, key=lambda k: (table[k]["summary"]["cost_per_solved_usd"][0]
                                             if table[k]["summary"]["cost_per_solved_usd"][0]
                                             else float("inf")))
        for label in order:
            s = table[label]["summary"]
            print(f"{label},{_fmt(s['solve_rate'])},{_fmt(s['cost_per_task'])},"
                  f"{_fmt(s['cost_per_solved_usd'])}")
        if args.json:
            path = Path(args.json)
            if path.exists():
                parser.error(f"--json output must be a new path: {path}")
            payload = {"table": table, "selections": {k: {t: list(p)
                                                         for t, p in v.items()}
                                                      for k, v in selections.items()}}
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        return 0

    function = args.function or records[0]["function_pred"]
    table, fn, pairs = evaluate(records, function, args.reps, args.mc_seed,
                                tau=args.tau, rework=args.rework, loto=args.loto,
                                restrict_harness=args.restrict_harness)
    selection = fn.select(pairs)
    print(f"tier2 selects: {selection[0].name}|{selection[1].name} "
          f"(tau={fn.tau}, rework=${fn.downstream_rework_usd}, "
          f"{'loto' if args.loto else 'in-sample'}, "
          f"restrict={args.restrict_harness or 'none'})")
    print("policy,solve_rate [95% CI],cost_per_task,cost_per_solved")
    order = sorted(table, key=lambda k: (table[k]["summary"]["cost_per_solved_usd"][0]
                                          if table[k]["summary"]["cost_per_solved_usd"][0]
                                          else float("inf")))
    for label in order:
        s = table[label]["summary"]
        print(f"{label},{_fmt(s['solve_rate'])},{_fmt(s['cost_per_task'])},"
              f"{_fmt(s['cost_per_solved_usd'])}")
    if args.json:
        path = Path(args.json)
        if path.exists():
            parser.error(f"--json output must be a new path: {path}")
        path.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
