"""Retained analysis functions, extracted without changing their bodies."""
import collections
import statistics
from collections import defaultdict
from decimal import Decimal

import harnesses
import models


def reconstruct_choices(records, policies):
    """Consume a private policy set; retain ledger order and all prior updates."""
    output, previous = [], None
    seen = set()
    for row in records:
        identity = (row['run_id'], row['task_id'], row['attempt'])
        if identity in seen:
            raise ValueError('duplicate routed identity')
        seen.add(identity)
        if type(row['verified']) is not bool:
            raise ValueError('unjudged observation cannot update reconstructed policy')
        fn = policies[row['function_pred']]
        hs = {h.name: h for h in harnesses.harnesses_for(fn.function)}
        pairs = [(models.MODEL_CATALOG[k.split('|')[0]], hs[k.split('|')[1]])
                 for k in fn.estimates]
        actual = (models.MODEL_CATALOG[row['model']], hs[row['harness']])
        if row['attempt'] == 1:
            if row['escalated_from'] is not None:
                raise ValueError('initial attempt has an escalation source')
            choice = fn.select(pairs)
        else:
            if (previous is None or previous['task_id'] != row['task_id']
                    or previous['run_id'] != row['run_id']
                    or previous['function_pred'] != row['function_pred']
                    or previous['attempt'] + 1 != row['attempt']
                    or previous['verified'] or row['attempt'] != 2
                    or row['escalated_from'] != previous['model']):
                raise ValueError('broken escalation chain')
            prev_pair = (models.MODEL_CATALOG[previous['model']], hs[previous['harness']])
            choice = fn.escalation_candidate(prev_pair[0], fn.estimate(*prev_pair).p_success, pairs)
        estimate = fn.estimate(*actual)
        output.append({
            'record': dict(row), 'posterior_before_attempt': estimate.p_success,
            'objective_before_attempt': fn.expected_cost(*actual),
            'tau': fn.tau, 'rework_usd': fn.downstream_rework_usd,
            'reconstructed_choice': [choice[0].name, choice[1].name] if choice else None,
            'choice_matches_record': choice is not None and
                (choice[0].name, choice[1].name) == (row['model'], row['harness']),
        })
        fn.update(*actual, success=row['verified'], cost=row['cost_usd'])
        previous = row
    return output


def cost_partition(records):
    """Independent task partition of retained attempt expenditure (exact decimals)."""
    grouped = defaultdict(list)
    seen = set()
    for row in records:
        identity = (row['run_id'], row['task_id'], row['attempt'])
        if identity in seen:
            raise ValueError('duplicate attempt in cost partition')
        seen.add(identity)
        grouped[identity[:2]].append(row)
    direct = sum((Decimal(str(r['cost_usd'])) for r in records), Decimal(0))
    partitioned = sum((sum((Decimal(str(r['cost_usd'])) for r in rows), Decimal(0))
                       for rows in grouped.values()), Decimal(0))
    finals = [max(rows, key=lambda r:r['attempt']) for rows in grouped.values()]
    final_only = sum((Decimal(str(r['cost_usd'])) for r in finals), Decimal(0))
    return {'task_instances':len(grouped), 'attempts':len(records),
            'direct_spend_usd':str(direct), 'partitioned_spend_usd':str(partitioned),
            'cost_conserved':direct == partitioned, 'final_row_spend_usd':str(final_only),
            'omitted_spend_usd':str(direct-final_only),
            'final_completed':sum(bool(r['completed']) for r in finals),
            'final_verified':sum(bool(r['verified']) for r in finals)}


def validate_linked_inputs(downstream, upstreams, upstream_models):
    """Require a one-to-one upstream-artifact / downstream-task relation.

    Historical task IDs encode upstream task, model and attempt. Ambiguous,
    missing or duplicated links must fail before any averages are formed.
    """
    import re
    inst = collections.defaultdict(list)
    for r in downstream:
        inst[r["task_id"]].append(r)
    up_cost = {}
    for records in upstreams:
        for r in records:
            key = (r['task_id'], r['model'], r['attempt'])
            if key in up_cost:
                raise ValueError(f'duplicate upstream identity: {key}')
            up_cost[key] = r['cost_usd']
    links = {}
    for tid, attempts in sorted(inst.items()):
        match = re.fullmatch(r'CODE-IMPL-(.+)-a([1-9][0-9]*)', tid)
        if not match:
            raise ValueError(f'malformed downstream link: {tid}')
        stem, number = match.groups()
        matching = [m for m in upstream_models if stem.endswith('-'+m)]
        if len(matching) != 1:
            raise ValueError(f'unknown or ambiguous upstream model: {tid}')
        model = matching[0]
        key = ('REQ-'+stem[:-(len(model)+1)], model, int(number))
        if key not in up_cost:
            raise ValueError(f'missing upstream identity: {key}')
        ordered = sorted(attempts, key=lambda r: r['attempt'])
        if [r['attempt'] for r in ordered] != list(range(1, len(ordered)+1)):
            raise ValueError(f'duplicate or noncontiguous downstream attempts: {tid}')
        if any(type(r['verified']) is not bool for r in ordered):
            raise ValueError(f'unjudged downstream attempt: {tid}')
        links[tid] = key
    if len(set(links.values())) != len(links) or set(links.values()) != set(up_cost):
        raise ValueError('upstream/downstream artifact relation is not one-to-one and complete')
    return inst, up_cost, links


def retry_accounting(downstream, upstreams, upstream_models):
    """Spend to first pass after validating complete artifact joins."""
    inst, up_cost, links = validate_linked_inputs(downstream, upstreams, upstream_models)
    by = collections.defaultdict(lambda: {"first": [], "ever": [], "spend": [], "up": []})
    for tid, attempts in sorted(inst.items()):
        suite_task, model, _ = links[tid]
        seq = [(r["verified"], r["cost_usd"]) for r in sorted(attempts, key=lambda r: r["attempt"])]
        spend, passed = 0.0, False
        for verified, cost in seq:
            spend += cost
            if verified:
                passed = True
                break
        ups = [c for (t, m, a), c in up_cost.items() if m == model and t == suite_task]
        by[model]["first"].append(seq[0][0])
        by[model]["ever"].append(passed)
        by[model]["spend"].append(spend)
        by[model]["up"].append(statistics.mean(ups))
    table = {}
    for model, d in sorted(by.items()):
        up = statistics.mean(d["up"])
        spend = statistics.mean(d["spend"])
        table[model] = {
            "n": len(d["first"]),
            "p_pass1": statistics.mean(d["first"]),
            "p_ever": statistics.mean(d["ever"]),
            "e_downstream_spend": spend,
            "e_lifecycle": up + spend,
        }
    return table


def multi_run_arms(arm_a_reps, arm_b_reps):
    """C7 multi-run: per-repetition live-arm summaries plus aggregates.

    Each repetition is one independent routed run; the final-attempt rule
    is applied within a repetition only, never across repetitions."""
    def per_rep(records):
        finals = {}
        for r in records:
            if r["task_id"] not in finals or r["attempt"] > finals[r["task_id"]][0]:
                finals[r["task_id"]] = (r["attempt"], bool(r["verified"]))
        solved = sum(1 for _, flag in finals.values() if flag)
        spend = sum(r["cost_usd"] for r in records)
        return {"solved": solved, "tasks": len(finals), "spend_usd": spend,
                "cost_per_solved_usd": (spend / solved) if solved else None}

    def aggregate(reps):
        out = {"repetitions": len(reps), "per_rep": list(reps)}
        if not reps:
            return out
        cps = [r["cost_per_solved_usd"] for r in reps
               if r["cost_per_solved_usd"] is not None]
        out["mean_solved"] = statistics.mean(r["solved"] for r in reps)
        out["mean_tasks"] = statistics.mean(r["tasks"] for r in reps)
        out["mean_spend_usd"] = statistics.mean(r["spend_usd"] for r in reps)
        out["mean_cost_per_solved_usd"] = statistics.mean(cps) if cps else None
        out["stdev_cost_per_solved_usd"] = (
            statistics.stdev(cps) if len(cps) > 1 else None)
        return out

    cheap = aggregate([per_rep(r) for r in arm_a_reps])
    tier2 = aggregate([per_rep(r) for r in arm_b_reps])
    a, b = cheap["mean_cost_per_solved_usd"], tier2["mean_cost_per_solved_usd"]
    if a is not None and b:
        # negative = cheap-first arm cheaper per solved task
        cheap["cheap_first_vs_tier2_pct"] = (a - b) / b * 100
    return {"cheap_first": cheap, "tier2_default": tier2}


def _ablation_summary(unrestricted, req_locked, generic_locked):
    """Tier-2 cost-per-solved means and the joint-selection ablation value.

    The H4' criterion compares joint (model x harness) selection against
    the *best fixed harness*, so both single-harness restrictions are
    replayed and the cheaper tier-2 mean is the fixed-harness baseline."""
    def cps(table):
        value = table["tier2"]["summary"]["cost_per_solved_usd"][0]
        return value
    values = {
        "unrestricted": cps(unrestricted),
        "req_locked": cps(req_locked),
        "generic_locked": cps(generic_locked),
    }
    summary = dict(values)
    fixed = [v for v in (values["req_locked"], values["generic_locked"])
             if v is not None]
    if fixed:
        summary["best_fixed_harness"] = min(fixed)
    if values["unrestricted"] is not None and fixed:
        best = min(fixed)
        # negative = unrestricted selection cheaper than the best fixed harness
        summary["unrestricted_vs_best_fixed_pct"] = (
            (values["unrestricted"] - best) / best * 100)
    return summary
