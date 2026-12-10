
from web_search_agent import validate_answer_links

search_results = [
    {
        "title": "Python Documentation",
        "url": "https://docs.python.org/3.14/",
        "snippet": "Official Python documentation"
    },
    {
        "title": "Python Website",
        "url": "https://www.python.org/",
        "snippet": "Official Python website"
    }
]

answer = """
Python 3.14 introduces several improvements.

Read more:
[Python Documentation](https://docs.python.org/3.14/)

Visit:
[Fake Python Website](https://fake-python-site.com)

Official website:
https://www.python.org/
"""

validated_answer = validate_answer_links(
    answer,
    search_results
)

print(validated_answer)
