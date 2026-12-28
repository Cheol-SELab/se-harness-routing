"""Recompute selected paper results from the bundled projections, offline."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import analysis
import policy
import router_eval

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def verify_inputs():
    manifest = json.loads((ROOT / "checksums.json").read_text("utf8"))
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents: {name}")


def load(name):
    return json.loads((DATA / f"{name}.json").read_text("utf8"))


def initial(arm):
    return policy.load_policies(DATA / f"{arm}-initial.json")


def routed():
    arms = [load("P1"), load("P2")]
    tasks = {r["task_id"] for r in load("v3")}
    rows, matches = [], 0
    for arm, runs in zip(("P1", "P2"), arms):
        if len(runs) != 5:
            raise ValueError("Expected five repetitions")
        for i, run in enumerate(runs, 1):
            if {r["run_id"] for r in run} != {f"{arm}-{i}"}:
                raise ValueError("Run identity mismatch")
            if {r["task_id"] for r in run if r["attempt"] == 1} != tasks:
                raise ValueError("Task coverage mismatch")
            choices = analysis.reconstruct_choices(run, initial(arm))
            matches += sum(c["choice_matches_record"] for c in choices)
            rows.extend(run)
    part = analysis.cost_partition(rows)
    omitted = Decimal(part["omitted_spend_usd"])
    part["omitted_pct"] = float(100 * omitted / Decimal(part["direct_spend_usd"]))
    part["matching_choices"] = matches
    return {"accounting": part, "comparison": analysis.multi_run_arms(*arms),
            "camera": [r for r in arms[0][0]
                       if r["task_id"] == "GT-DEV-CAMERA-section-separated"]}


def sensitivity():
    fn = initial("P2")["requirements-gen"]
    pairs = router_eval.candidate_pairs(load("v3"), fn.function)
    results = []
    for tau in (0.5, 0.6, 0.8):
        for cost in (0.01, 0.1, 5.0):
            fn.tau, fn.downstream_rework_usd = tau, cost
            model, harness = fn.select(pairs)
            results.append([tau, cost, model.name, harness.name,
                            fn.estimate(model, harness).p_success])
    return results


def linked(family):
    data = load("linked-" + family)
    args = data["down"], data["up"], ("openai-cheap", "anthropic-mid", "anthropic-frontier")
    groups, _, _ = analysis.validate_linked_inputs(*args)
    if any(len(seq) != 3 for seq in groups.values()):
        raise ValueError("Expected three attempts per linked task")
    return {"by_model": analysis.retry_accounting(*args),
            "no_pass": sorted(k for k, seq in groups.items()
                              if not any(r["verified"] for r in seq))}


def replay(dataset):
    rows = load(dataset)
    tables = [router_eval.evaluate(rows, "requirements-gen", reps=500, mc_seed=1,
                                   restrict_harness=h)[0]
              for h in (None, "req-harness", "generic-harness")]
    return {"comparison": analysis._ablation_summary(*tables),
            "tier2": [t["tier2"] for t in tables]}


def compute(heavy=False):
    verify_inputs()
    result = routed()
    result["initial_selection"] = sensitivity()
    result["linked"] = {k: linked(k) for k in "ABC"}
    if heavy:
        result["replay"] = {k: replay(k) for k in ("v3", "v4")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heavy", action="store_true", help="include 500-draw v3/v4 replay")
    print(json.dumps(compute(parser.parse_args().heavy), indent=2, allow_nan=False))
