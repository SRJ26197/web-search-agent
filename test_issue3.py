
import web_search_agent as agent


# Mock successful search results.
expected_results = [
    {
        "title": "Example result",
        "url": "https://example.com",
        "snippet": "Example search result."
    }
]

agent.search_web = lambda question: expected_results


# Simulate an LLM failure.
def failing_llm():
    raise RuntimeError("Sensitive internal API error")


agent.build_web_search_agent = failing_llm


response = agent.ask_web_search_agent(
    "What are the latest developments in AI?"
)


print("User-facing answer:", response["answer"])

# Raw error must not appear in the response.
assert "Sensitive internal API error" not in response["answer"]

# Friendly error must be returned.
assert "temporarily unavailable" in response["answer"]

# Search results must be preserved.
assert response["results"] == expected_results

print("\nTEST 1 PASSED")
