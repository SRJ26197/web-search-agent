
from ddgs import DDGS
import time

query = "IMDb top rated Netflix TV shows"

print("Starting direct web search...")
start = time.time()

try:
    results = DDGS(timeout=15).text(
        query,
        max_results=5
    )

    print(f"\nCompleted in {time.time() - start:.2f} seconds")

    for index, result in enumerate(results or [], start=1):
        print(f"\n{index}. {result.get('title')}")
        print("URL:", result.get('href'))
        print("Description:", result.get('body'))

    if not results:
        print("No results returned.")

except Exception as error:
    print("Search error:", error)
