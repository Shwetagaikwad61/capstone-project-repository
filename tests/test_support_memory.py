import unittest
from unittest.mock import Mock, patch

from app.main import ask_support
from app.schemas import SupportQuestion


class SupportMemoryTests(unittest.TestCase):
    @patch("app.main.Path.is_dir", return_value=True)
    def test_paging_failure_and_retry(self, _):
        question = SupportQuestion(question="Missing items?")
        support = Mock()
        support.answer.side_effect = [
            OSError("The paging file is too small (os error 1455)"),
            {"answer": "Recovered"},
            FileNotFoundError("missing checkpoint"),
        ]
        with patch.dict("sys.modules", {"app.support": support}):
            result = ask_support(question)
            self.assertTrue(result["refused"])
            self.assertEqual(result["guardrails"]["reason"], "low_memory")
            self.assertEqual(ask_support(question)["answer"], "Recovered")
            with self.assertRaises(FileNotFoundError):
                ask_support(question)
