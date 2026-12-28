import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import models


CONTEXT = {"task_id": "T-1", "step": 0, "budget": 4,
           "required": ["alpha", "beta"], "forbidden": ["zzz"]}


class ModelTests(unittest.TestCase):
    def test_explicit_effort_payload_and_legacy_omission(self):
        spec=models.MODEL_CATALOG['openai-mid']
        response={'choices':[{'message':{'content':'artifact'}}],
                  'usage':{'prompt_tokens':11,'completion_tokens':23}}
        for effort in (None,'low','medium'):
            with self.subTest(effort=effort):
                adapter=models.make_adapter(spec,'real',reasoning_effort=effort)
                with patch.object(adapter,'_api_key',return_value='test-only'), \
                     patch.object(adapter,'_post',return_value=response) as post:
                    result=adapter.complete([{'role':'user','content':'request'}],
                                            {'reasoning_effort':'high'})
                payload=post.call_args.args[2]
                if effort is None: self.assertNotIn('reasoning_effort',payload)
                else: self.assertEqual(payload['reasoning_effort'],effort)
                self.assertEqual(result['usage'],models.Usage(11,23))
                self.assertEqual(payload['messages'],[{'role':'user','content':'request'}])

    def test_effort_cannot_be_silently_ignored_or_invalid(self):
        for name,kind,effort in [('mock-mid','mock','low'),
                                ('anthropic-mid','real','low'),
                                ('openai-mid','real','none'),
                                ('openai-mid','real','invalid')]:
            with self.subTest(name=name,effort=effort),self.assertRaises(ValueError):
                models.make_adapter(models.MODEL_CATALOG[name],kind,reasoning_effort=effort)

    def test_mock_is_deterministic(self):
        spec = models.MODEL_CATALOG["mock-mid"]
        a = models.MockModel(spec, seed=7).complete([], CONTEXT)
        b = models.MockModel(spec, seed=7).complete([], CONTEXT)
        self.assertEqual(a, b)
        c = models.MockModel(spec, seed=8).complete([], CONTEXT)
        self.assertNotEqual(a["usage"].input_tokens, c["usage"].input_tokens)

    def test_mock_done_marker_and_keywords(self):
        spec = models.MODEL_CATALOG["mock-frontier"]
        adapter = models.MockModel(spec, seed=3)
        texts = [adapter.complete([], {**CONTEXT, "step": s})["text"] for s in range(4)]
        self.assertTrue(texts[-1].rstrip().endswith("DONE"))
        if "- alpha" in texts[-1]:
            self.assertIn("- beta", texts[-1])

    def test_mock_rejects_nonmock_spec(self):
        with self.assertRaises(ValueError):
            models.MockModel(models.MODEL_CATALOG["openai-cheap"], seed=0)

    def test_cost_usd(self):
        spec = models.MODEL_CATALOG["mock-cheap"]
        cost = models.cost_usd(spec, models.Usage(1_000_000, 1_000_000))
        self.assertAlmostEqual(cost, 0.10 + 0.30)

    def test_make_adapter_kinds(self):
        spec = models.MODEL_CATALOG["mock-cheap"]
        self.assertIsInstance(models.make_adapter(spec, "mock", seed=1), models.MockModel)
        real = models.make_adapter(models.MODEL_CATALOG["openai-cheap"], "real")
        self.assertIsInstance(real, models.OpenAIModel)
        self.assertFalse(real.is_mock)
        anthropic = models.make_adapter(models.MODEL_CATALOG["anthropic-mid"], "real")
        self.assertIsInstance(anthropic, models.AnthropicModel)

    def test_real_adapter_requires_key(self):
        saved = os.environ.pop("OPENAI_API_KEY", None)
        try:
            adapter = models.OpenAIModel(models.MODEL_CATALOG["openai-cheap"])
            with self.assertRaises(RuntimeError):
                adapter._api_key()
        finally:
            if saved is not None:
                os.environ["OPENAI_API_KEY"] = saved

    def test_catalog_names_unique(self):
        self.assertEqual(len(models.MODEL_CATALOG),
                         len(models.MOCK_MODELS) + len(models.REAL_MODELS))

    def test_load_dotenv_overrides_placeholder_env(self):
        # Machine-level placeholders (OPENAI_API_KEY=1 on this workstation)
        # must not shadow the explicit --env-file, which is authoritative.
        with tempfile.TemporaryDirectory() as d:
            env_path = Path(d) / "env"
            env_path.write_text("OPENAI_API_KEY=real-key\n", encoding="utf-8")
            saved = os.environ.get("OPENAI_API_KEY")
            os.environ["OPENAI_API_KEY"] = "1"
            try:
                loaded = models.load_dotenv(env_path)
                self.assertEqual(loaded, 1)
                self.assertEqual(os.environ["OPENAI_API_KEY"], "real-key")
            finally:
                if saved is None:
                    os.environ.pop("OPENAI_API_KEY", None)
                else:
                    os.environ["OPENAI_API_KEY"] = saved

    def test_load_dotenv_keeps_vars_absent_from_file(self):
        with tempfile.TemporaryDirectory() as d:
            env_path = Path(d) / "env"
            env_path.write_text("SE_HARNESS_TEST_FILE=x\n", encoding="utf-8")
            saved_file = os.environ.get("SE_HARNESS_TEST_FILE")
            saved_keep = os.environ.get("SE_HARNESS_TEST_KEEP")
            os.environ["SE_HARNESS_TEST_KEEP"] = "keep"
            try:
                models.load_dotenv(env_path)
                self.assertEqual(os.environ["SE_HARNESS_TEST_KEEP"], "keep")
                self.assertEqual(os.environ["SE_HARNESS_TEST_FILE"], "x")
            finally:
                for key, saved in (("SE_HARNESS_TEST_FILE", saved_file),
                                   ("SE_HARNESS_TEST_KEEP", saved_keep)):
                    if saved is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = saved

    def test_load_dotenv_missing_file(self):
        self.assertEqual(models.load_dotenv("does/not/exist.env"), 0)


if __name__ == "__main__":
    unittest.main()
