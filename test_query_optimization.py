
import unittest
from unittest.mock import Mock, patch

import web_search_agent as agent


class TestQueryOptimization(unittest.TestCase):

    @patch("web_search_agent.build_web_search_agent")
    def test_query_is_optimized(self, mock_builder):
        mock_llm = Mock()
        mock_llm.invoke.return_value = Mock(
            content="best camera smartphones under 30000 India"
        )
        mock_builder.return_value = mock_llm

        result = agent.generate_search_query(
            "Which are the best camera smartphones under 30000 in India?"
        )

        self.assertEqual(
            result,
            "best camera smartphones under 30000 India"
        )

    @patch("web_search_agent.build_web_search_agent")
    def test_original_question_used_when_llm_fails(self, mock_builder):
        mock_builder.side_effect = RuntimeError("API unavailable")

        question = "What are the latest developments in agentic AI?"

        result = agent.generate_search_query(question)

        self.assertEqual(result, question)

    @patch("web_search_agent.build_web_search_agent")
    def test_original_question_used_for_empty_response(self, mock_builder):
        mock_llm = Mock()
        mock_llm.invoke.return_value = Mock(content="")
        mock_builder.return_value = mock_llm

        question = "Explain how photosynthesis works."

        result = agent.generate_search_query(question)

        self.assertEqual(result, question)

    @patch("web_search_agent.build_web_search_agent")
    def test_original_question_used_for_long_response(self, mock_builder):
        mock_llm = Mock()
        mock_llm.invoke.return_value = Mock(content="A" * 301)
        mock_builder.return_value = mock_llm

        question = "Best smartphones under 30000"

        result = agent.generate_search_query(question)

        self.assertEqual(result, question)


if __name__ == "__main__":
    unittest.main(verbosity=2)
