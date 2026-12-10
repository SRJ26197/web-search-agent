
import unittest
from unittest.mock import Mock, patch

import web_search_agent as agent


class TestSearchFallback(unittest.TestCase):

    def test_primary_results_are_not_mixed_with_fallback(self):
        primary_results = [
            {
                "title": "Relevant result 1",
                "href": "https://example.com/1",
                "body": "Relevant information."
            },
            {
                "title": "Relevant result 2",
                "href": "https://example.com/2",
                "body": "More relevant information."
            }
        ]

        primary = Mock()
        primary.text.return_value = primary_results

        fallback = Mock()
        fallback.text.return_value = [
            {
                "title": "Unrelated result",
                "href": "https://unrelated.com",
                "body": "Unrelated information."
            }
        ]

        with patch.object(
            agent,
            "DDGS",
            side_effect=[primary, fallback]
        ) as mock_ddgs:

            results = agent.search_web("test search", max_results=5)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "Relevant result 1")
        self.assertEqual(results[1]["title"], "Relevant result 2")

        # Fallback must not be called when primary has usable results.
        self.assertEqual(mock_ddgs.call_count, 1)

    def test_fallback_runs_when_primary_returns_no_results(self):
        fallback_results = [
            {
                "title": "Fallback result",
                "href": "https://example.com/fallback",
                "body": "Fallback information."
            }
        ]

        primary = Mock()
        primary.text.return_value = []

        fallback = Mock()
        fallback.text.return_value = fallback_results

        with patch.object(
            agent,
            "DDGS",
            side_effect=[primary, fallback]
        ) as mock_ddgs:

            results = agent.search_web("test search", max_results=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Fallback result")
        self.assertEqual(mock_ddgs.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
