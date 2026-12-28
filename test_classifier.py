import unittest

import classifier
from tasks import Task


def make_task(request):
    return Task(task_id="T", request=request,
                verifier={"type": "keyword", "required": ["x"]})


class HeuristicClassifierTests(unittest.TestCase):
    def setUp(self):
        self.clf = classifier.HeuristicClassifier()

    def test_routes_requirements_request(self):
        function, confidence = self.clf.classify(
            make_task("요구사항 명세를 작성하라. 각 requirement는 shall 문을 쓴다."))
        self.assertEqual(function, "requirements-gen")
        self.assertGreater(confidence, 0.5)

    def test_routes_code_request(self):
        function, _ = self.clf.classify(
            make_task("Fix the bug in parser.py and keep the tests passing."))
        self.assertEqual(function, "code-modify")

    def test_unmatched_falls_back_with_min_confidence(self):
        function, confidence = self.clf.classify(make_task("zebra zebra zebra"))
        self.assertEqual(function, classifier.DEFAULT_FUNCTION)
        self.assertEqual(confidence, classifier.MIN_CONFIDENCE)


class _FakeAdapter:
    def __init__(self, text):
        self.text = text

    def complete(self, messages, context):
        return {"text": self.text, "usage": None}


class LLMClassifierTests(unittest.TestCase):
    def test_parses_exact_label(self):
        clf = classifier.LLMClassifier(_FakeAdapter("requirements-gen"))
        function, confidence = clf.classify(make_task("anything"))
        self.assertEqual((function, confidence), ("requirements-gen", 0.9))

    def test_unrecognized_falls_back(self):
        clf = classifier.LLMClassifier(_FakeAdapter("i do not know"))
        function, _ = clf.classify(make_task("fix this code bug"))
        self.assertEqual(function, "code-modify")


if __name__ == "__main__":
    unittest.main()
