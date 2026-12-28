"""Tier-2 per-function routing policy for SE-Harness-Routing.

Each function keeps, per (model, harness) pair, a Beta posterior over the
success probability and an exponential moving average of observed direct
cost. Selection minimizes expected lifecycle cost

    E[C] = E[C_direct] + (1 - p_success) * downstream_rework

subject to p_success >= tau. If no candidate clears tau, the candidate with
the highest posterior mean is chosen. Estimates persist to policy.json so a
run can warm-start from earlier observations (online update in the plan).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Estimate:
    alpha: float = 1.0    # Beta prior: uniform
    beta: float = 1.0
    cost_ema: float = None
    n: int = 0

    @property
    def p_success(self):
        return self.alpha / (self.alpha + self.beta)


@dataclass
class FunctionPolicy:
    function: str
    tau: float = 0.5                    # minimum acceptable success probability
    downstream_rework_usd: float = 1.0  # expected downstream rework on failure
    cost_smoothing: float = 0.3         # EMA weight for new cost observations
    estimates: dict = field(default_factory=dict)   # "model|harness" -> Estimate

    def _key(self, model, harness):
        return f"{model.name}|{harness.name}"

    def estimate(self, model, harness):
        return self.estimates.get(self._key(model, harness), Estimate())

    def expected_cost(self, model, harness):
        est = self.estimate(model, harness)
        direct = est.cost_ema if est.cost_ema is not None else model.est_cost_usd
        return direct + (1.0 - est.p_success) * self.downstream_rework_usd

    def select(self, candidates):
        """candidates: [(ModelSpec, Harness)] -> chosen pair."""
        feasible = [c for c in candidates if self.estimate(*c).p_success >= self.tau]
        pool = feasible or candidates
        key = (lambda c: self.expected_cost(*c)) if feasible else (
            lambda c: -self.estimate(*c).p_success)
        return min(pool, key=key)

    def escalation_candidate(self, current, current_p, candidates):
        """Cheapest candidate on a strictly higher model tier, or None."""
        better = [(m, h) for m, h in candidates
                  if m.tier > current.tier and self.estimate(m, h).p_success >= current_p]
        return min(better, key=lambda c: self.expected_cost(*c)) if better else None

    def update(self, model, harness, success, cost):
        est = self.estimates.setdefault(self._key(model, harness), Estimate())
        if success:
            est.alpha += 1.0
        else:
            est.beta += 1.0
        est.cost_ema = cost if est.cost_ema is None else (
            (1 - self.cost_smoothing) * est.cost_ema + self.cost_smoothing * cost)
        est.n += 1


DEFAULT_TAU = {"requirements-gen": 0.5, "code-modify": 0.6}
DEFAULT_REWORK = {"requirements-gen": 5.0, "code-modify": 1.0}


def default_policy_set():
    from tasks import FUNCTIONS
    return {f: FunctionPolicy(f, tau=DEFAULT_TAU[f],
                              downstream_rework_usd=DEFAULT_REWORK[f])
            for f in FUNCTIONS}


def save_policies(policies, path):
    data = {}
    for function, policy in policies.items():
        data[function] = {
            "tau": policy.tau,
            "downstream_rework_usd": policy.downstream_rework_usd,
            "estimates": {k: {"alpha": e.alpha, "beta": e.beta,
                              "cost_ema": e.cost_ema, "n": e.n}
                          for k, e in policy.estimates.items()},
        }
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_policies(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    policies = {}
    for function, record in raw.items():
        policy = FunctionPolicy(function, tau=record["tau"],
                                downstream_rework_usd=record["downstream_rework_usd"])
        for key, est in record.get("estimates", {}).items():
            policy.estimates[key] = Estimate(est["alpha"], est["beta"],
                                             est.get("cost_ema"), est.get("n", 0))
        policies[function] = policy
    return policies
