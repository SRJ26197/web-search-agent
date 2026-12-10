
from ddgs import DDGS

query = "best Netflix shows 2025"

backends = ["startpage", "yahoo", "duckduckgo", "brave"]

for backend in backends:
    print(f"\n{'=' * 60}")
    print(f"BACKEND: {backend}")
    print("=" * 60)

    try:
        results = DDGS(timeout=15).text(
            query,
            max_results=5,
            backend=backend,
            region="in-en"
        )

        for i, result in enumerate(results or [], start=1):
            print(f"\n{i}. {result.get('title')}")
            print(f"URL: {result.get('href')}")
            print(f"SNIPPET: {result.get('body')}")

        if not results:
            print("No results returned.")

    except Exception as error:
        print(f"FAILED: {type(error).__name__}: {error}")
