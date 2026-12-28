"""Model catalog and adapters for SE-Harness-Routing.

Adapters return plain text; a response ending with a line containing only
"DONE" marks completion (see DESIGN.md). Token usage is reported per
call so the runner can compute USD cost from the catalog prices.

Mock models are deterministic capability simulations for pipeline
verification. Their outputs are not empirical evidence.
"""

import hashlib
import json
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


PRICING_NOTE = ("Prices re-verified 2026-10-19 against official list prices: OpenAI "
                "developers.openai.com/api/docs/pricing (gpt-6-luna 0.10/0.50, "
                "gpt-6.1-sol 2/10, gpt-6-astra 10/50) and Anthropic "
                "platform.claude.com rate card effective 2026-10-07 "
                "(claude-haiku-5-5 0.10/0.50 for prompts up to 100K tokens, "
                "claude-sonnet-5-5 2/10, claude-opus-5-5 4/20). Standard-tier "
                "prices only; cache, batch, flex and fast-mode variants are not "
                "modeled. Re-verify again before any new real run.")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str          # mock | openai | anthropic | openai-compatible
    tier: int              # higher tier = stronger and (usually) pricier
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    est_cost_usd: float    # expected per-task cost prior, used before data exists
    competence: float = 0.0   # mock-only base success probability in [0,1]
    model_id: str = None   # provider-side model name for real adapters


MOCK_MODELS = (
    ModelSpec("mock-cheap", "mock", tier=0, input_usd_per_mtok=0.10,
              output_usd_per_mtok=0.30, est_cost_usd=0.002, competence=0.45),
    ModelSpec("mock-mid", "mock", tier=1, input_usd_per_mtok=0.60,
              output_usd_per_mtok=1.80, est_cost_usd=0.010, competence=0.65),
    ModelSpec("mock-frontier", "mock", tier=2, input_usd_per_mtok=5.00,
              output_usd_per_mtok=15.00, est_cost_usd=0.060, competence=0.85),
)

# Real pool. Model IDs confirmed via GET /v1/models on 2026-10-15 (Anthropic)
# and 2026-10-19 (OpenAI); prices re-verified 2026-10-19 (see PRICING_NOTE).
# claude-fable-5-1 ($10/$50) is Anthropic's current flagship and can be added
# as a tier-3 spec if a stronger frontier is needed; it is omitted for now to
# keep tier semantics comparable with the pilot runs. open-local needs
# OPENAI_BASE_URL for the OpenAI-compatible endpoint.
REAL_MODELS = (
    ModelSpec("anthropic-cheap", "anthropic", tier=0, input_usd_per_mtok=0.10,
              output_usd_per_mtok=0.50, est_cost_usd=0.005,
              model_id="claude-haiku-5-5"),
    ModelSpec("anthropic-mid", "anthropic", tier=1, input_usd_per_mtok=2.00,
              output_usd_per_mtok=10.00, est_cost_usd=0.03,
              model_id="claude-sonnet-5-5"),
    ModelSpec("anthropic-frontier", "anthropic", tier=2, input_usd_per_mtok=4.00,
              output_usd_per_mtok=20.00, est_cost_usd=0.05,
              model_id="claude-opus-5-5"),
    ModelSpec("openai-cheap", "openai", tier=0, input_usd_per_mtok=0.10,
              output_usd_per_mtok=0.50, est_cost_usd=0.005, model_id="gpt-6-luna"),
    ModelSpec("openai-mid", "openai", tier=1, input_usd_per_mtok=2.00,
              output_usd_per_mtok=10.00, est_cost_usd=0.03, model_id="gpt-6.1-sol"),
    ModelSpec("openai-frontier", "openai", tier=2, input_usd_per_mtok=10.00,
              output_usd_per_mtok=50.00, est_cost_usd=0.12,
              model_id="gpt-6-astra"),
    ModelSpec("open-local", "openai-compatible", tier=1, input_usd_per_mtok=0.80,
              output_usd_per_mtok=2.50, est_cost_usd=0.02, model_id="kimi-k3"),
)

MODEL_CATALOG = {spec.name: spec for spec in (*MOCK_MODELS, *REAL_MODELS)}


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


def cost_usd(spec, usage):
    return (usage.input_tokens * spec.input_usd_per_mtok
            + usage.output_tokens * spec.output_usd_per_mtok) / 1_000_000


def _stable_random(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest, 16))


class MockModel:
    """Deterministic simulated model.

    The harness passes verifier keyword targets through ``context`` so the mock
    can emulate a passing or failing artifact. This models capability levels,
    not real solver behavior.
    """

    is_mock = True

    def __init__(self, spec, seed):
        if spec.provider != "mock":
            raise ValueError("MockModel requires a mock spec")
        self.spec = spec
        self.seed = seed

    def complete(self, messages, context):
        task_id = context["task_id"]
        step = context["step"]
        budget = context["budget"]
        affinity = context.get("affinity", 0.0)
        plan = _stable_random(self.seed, task_id, self.spec.name, "plan")
        planned_steps = min(budget, plan.randint(2, 4))
        success_draw = plan.random()
        jitter = _stable_random(self.seed, task_id, self.spec.name, "tok", step)
        usage = Usage(input_tokens=jitter.randint(150, 320),
                      output_tokens=jitter.randint(40, 120))
        if step + 1 < planned_steps:
            return {"text": f"step {step + 1}: inspecting inputs and planning next action",
                    "usage": usage}
        effective = min(0.98, self.spec.competence + affinity)
        required = list(context.get("required") or [])
        forbidden = list(context.get("forbidden") or [])
        if success_draw < effective:
            artifact = "Generated artifact.\n" + "\n".join(f"- {kw}" for kw in required)
        else:
            artifact = "Generated artifact.\n" + "\n".join(
                f"- {kw}" for kw in required[: len(required) // 2])
            if forbidden:
                artifact += f"\n- {forbidden[0]}"
        if not required:
            artifact = "Generated artifact (no structural targets)."
        return {"text": artifact + "\nDONE", "usage": usage}


class _HTTPModel:
    """Shared stdlib HTTP plumbing for real adapters."""

    is_mock = False
    api_url = None
    env_key = None

    def __init__(self, spec, timeout_sec=120):
        self.spec = spec
        self.timeout_sec = timeout_sec

    def _api_key(self):
        key = os.environ.get(self.env_key, "")
        if not key:
            raise RuntimeError(f"{self.env_key} is not set; real adapter calls need an API key")
        return key

    def _post(self, url, headers, payload):
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"{self.spec.name} HTTP {error.code}: {detail}") from error


class OpenAIModel(_HTTPModel):
    env_key = "OPENAI_API_KEY"

    def __init__(self, spec, timeout_sec=120, reasoning_effort=None):
        super().__init__(spec, timeout_sec)
        if reasoning_effort not in (None, 'low', 'medium'):
            raise ValueError('study reasoning effort must be low, medium or omitted')
        if reasoning_effort is not None and spec.provider != 'openai':
            raise ValueError('explicit study reasoning effort requires OpenAI provider')
        self.reasoning_effort = reasoning_effort
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com")

    def complete(self, messages, context):
        payload = {"model": self.spec.model_id,
                   "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}
        if self.reasoning_effort is not None:
            payload['reasoning_effort'] = self.reasoning_effort
        data = self._post(f"{self.base_url}/v1/chat/completions",
                          {"Authorization": f"Bearer {self._api_key()}"}, payload)
        usage = data.get("usage") or {}
        return {"text": data["choices"][0]["message"]["content"],
                "usage": Usage(int(usage.get("prompt_tokens", 0)),
                               int(usage.get("completion_tokens", 0)))}


class AnthropicModel(_HTTPModel):
    env_key = "ANTHROPIC_API_KEY"

    def complete(self, messages, context):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]}
                 for m in messages if m["role"] != "system"]
        payload = {"model": self.spec.model_id, "max_tokens": 4096,
                   "system": system, "messages": turns or [{"role": "user", "content": ""}]}
        data = self._post("https://api.anthropic.com/v1/messages",
                          {"x-api-key": self._api_key(), "anthropic-version": "2023-06-01"},
                          payload)
        usage = data.get("usage") or {}
        text = "".join(block.get("text", "") for block in data.get("content", []))
        return {"text": text,
                "usage": Usage(int(usage.get("input_tokens", 0)),
                               int(usage.get("output_tokens", 0)))}


def load_dotenv(path):
    """Load KEY=VALUE pairs from a .env file, overriding inherited process
    values for the keys it defines.

    The explicit ``--env-file`` is the authoritative key store for real runs;
    an inherited placeholder (this workstation carries a machine-level
    ``OPENAI_API_KEY=1``) must not shadow the real key in the file. Keys
    absent from the file keep their process value, if any.

    Never log or return the values. Callers pass an explicit path so tests
    stay isolated; the runner points this at the package .env.
    """
    path = Path(path)
    if not path.is_file():
        return 0
    loaded = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ[key] = value
            loaded += 1
    return loaded


def make_adapter(spec, adapter_kind, seed=None, timeout_sec=120, reasoning_effort=None):
    """adapter_kind: 'mock' or 'real'. Real selects the provider implementation."""
    if reasoning_effort is not None and (adapter_kind != 'real' or spec.provider != 'openai'):
        raise ValueError('explicit study reasoning effort requires a real OpenAI adapter')
    if adapter_kind == "mock" or spec.provider == "mock":
        return MockModel(spec, seed=seed if seed is not None else 0)
    if adapter_kind != "real":
        raise ValueError(f"unknown adapter kind {adapter_kind!r}")
    if spec.provider in ("openai", "openai-compatible"):
        return OpenAIModel(spec, timeout_sec=timeout_sec, reasoning_effort=reasoning_effort)
    if spec.provider == "anthropic":
        return AnthropicModel(spec, timeout_sec=timeout_sec)
    raise ValueError(f"no real adapter for provider {spec.provider!r}")


def default_pool(adapter_kind):
    if adapter_kind == "mock":
        return list(MOCK_MODELS)
    # Only providers with confirmed credentials are pooled by default.
    # OPENAI_API_KEY and ANTHROPIC_API_KEY are populated and verified
    # (2026-10-19); open-local stays out until OPENAI_BASE_URL is set.
    return [s for s in REAL_MODELS if s.provider in ("anthropic", "openai")]
