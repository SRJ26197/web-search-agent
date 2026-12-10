
import logging

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from web_search_agent import ask_web_search_agent, WebSearchError


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Web Search Agent")


class SearchRequest(BaseModel):
    question: str


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Web Search Agent</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 1000px;
            margin: 40px auto;
            padding: 0 20px;
            background: #f7f8fa;
            color: #222;
        }

        h1 {
            color: #17365d;
        }

        .search-box {
            display: flex;
            gap: 10px;
            margin: 25px 0;
        }

        input {
            flex: 1;
            padding: 13px;
            font-size: 16px;
            border: 1px solid #ccc;
            border-radius: 6px;
        }

        button {
            padding: 12px 24px;
            background: #1769aa;
            color: white;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 16px;
        }

        button:disabled {
            opacity: 0.6;
            cursor: wait;
        }

        .status, .error {
            margin: 15px 0;
        }

        .error {
            color: #b00020;
        }

        .history-item {
            background: white;
            padding: 20px;
            margin: 20px 0;
            border: 1px solid #ddd;
            border-radius: 8px;
        }

        .source {
            border: 1px solid #e0e0e0;
            padding: 12px;
            margin: 10px 0;
            border-radius: 6px;
            background: #fafafa;
        }

        .source a {
            color: #1769aa;
            font-weight: bold;
        }

        .answer {
            white-space: pre-wrap;
            line-height: 1.6;
        }
        .answer {
    line-height: 1.7;
    font-size: 15px;
    color: #303846;
    overflow-wrap: anywhere;
}

    .answer h1,
    .answer h2,
    .answer h3 {
        color: #17365d;
        margin-top: 24px;
        margin-bottom: 12px;
    }

    .answer p {
        margin: 12px 0;
    }

    .answer ul,
    .answer ol {
        padding-left: 25px;
        margin: 12px 0;
    }

    .answer li {
        margin-bottom: 8px;
    }

    .answer strong {
        color: #172b4d;
    }

    .answer table {
        width: 100%;
        border-collapse: collapse;
        margin: 18px 0;
        font-size: 14px;
        background: white;
    }

    .answer th,
    .answer td {
        border: 1px solid #dce2ea;
        padding: 12px;
        text-align: left;
        vertical-align: top;
    }

    .answer th {
        background: #edf3f9;
        color: #17365d;
    }

    .answer tr:nth-child(even) {
        background: #f8fafc;
    }

    .answer a {
        color: #1769aa;
        text-decoration: none;
    }

    .answer a:hover {
        text-decoration: underline;
    }

    .answer code {
        background: #eef1f5;
        padding: 3px 6px;
        border-radius: 4px;
    }

    .answer pre {
        background: #202938;
        color: white;
        padding: 15px;
        border-radius: 6px;
        overflow-x: auto;
    }
    </style>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js"></script>
</head>

<body>
    <h1>🌐 Web Search Agent</h1>

    <p>
        Ask a question. The agent searches the public web
        and displays its sources.
    </p>

    <div class="search-box">
        <input
            id="question"
            type="text"
            placeholder="e.g. Latest developments in agentic AI"
        >
        <button id="searchButton" onclick="searchWeb()">Search</button>
    </div>

    <div id="status" class="status"></div>
    <div id="error" class="error"></div>
    <div id="history"></div>

    <script>
        const searchHistory = [];

        async function searchWeb() {
            const input = document.getElementById("question");
            const button = document.getElementById("searchButton");
            const status = document.getElementById("status");
            const error = document.getElementById("error");

            const question = input.value.trim();

            error.textContent = "";

            if (!question) {
                error.textContent = "Please enter a question before searching.";
                return;
            }

            button.disabled = true;
            status.textContent = "Searching the web. Please wait...";

            try {
                const response = await fetch("/search", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ question: question })
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(
                        data.detail || "The search could not be completed."
                    );
                }

                searchHistory.unshift({
                    question: question,
                    answer: data.answer,
                    results: data.results || []
                });

                displayHistory();

                status.textContent = "Search completed successfully.";
                input.value = "";

            } catch (err) {
                error.textContent = err.message;
                status.textContent = "";

            } finally {
                button.disabled = false;
            }
        }

        function displayHistory() {
            const history = document.getElementById("history");
            history.replaceChildren();

            searchHistory.forEach(item => {
                const container = document.createElement("section");
                container.className = "history-item";

                const heading = document.createElement("h2");
                heading.textContent = "Question: " + item.question;
                container.appendChild(heading);

                const summaryHeading = document.createElement("h3");
                summaryHeading.textContent = "Summary";
                container.appendChild(summaryHeading);

                const answer = document.createElement("div");
                answer.className = "answer";

                // Convert Markdown into HTML
                const renderedMarkdown = marked.parse(item.answer || "", {
                    gfm: true,
                    breaks: true
                });

                // Sanitize HTML before displaying it
                answer.innerHTML = DOMPurify.sanitize(renderedMarkdown);

                // Open answer links in a new tab
                answer.querySelectorAll("a").forEach(link => {
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                });

                container.appendChild(answer);

                const sourcesHeading = document.createElement("h3");
                sourcesHeading.textContent = "Sources";
                container.appendChild(sourcesHeading);

                if (item.results.length === 0) {
                    const message = document.createElement("p");
                    message.textContent =
                        "No structured search results were returned.";
                    container.appendChild(message);
                }

                item.results.forEach((result, index) => {
                const source = document.createElement("div");
                source.className = "source";

                // Source title
                const title = document.createElement("p");

                if (result.url) {
                    const link = document.createElement("a");

                    link.href = result.url;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    link.textContent = result.title || "Untitled source";

                    title.appendChild(link);
                } else {
                    title.textContent = result.title || "Untitled source";
                }

                source.appendChild(title);

                // Display domain instead of the complete URL
                let domain = result.domain || "";

                if (!domain && result.url) {
                    try {
                        domain = new URL(result.url).hostname;
                    } catch (error) {
                        domain = "";
                    }
                }

                // Do not display localhost as the source domain
                if (
                    domain &&
                    !["localhost", "127.0.0.1", "::1"].includes(domain)
                ) {
                    const domainElement = document.createElement("div");

                    domainElement.style.color = "#666";
                    domainElement.style.fontSize = "13px";
                    domainElement.textContent = domain;

                    source.appendChild(domainElement);
                }

                // Source description
                const snippet = document.createElement("p");
                snippet.textContent = result.snippet || "";

                source.appendChild(snippet);

                container.appendChild(source);
            });

                history.appendChild(container);
            });
        }

        document.getElementById("question").addEventListener(
            "keydown",
            function(event) {
                if (event.key === "Enter") {
                    searchWeb();
                }
            }
        );
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


@app.post("/search")
def search(request: SearchRequest):
    question = request.question.strip()

    if not question:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail="Please enter a question before searching."
        )

    try:
        return ask_web_search_agent(question)

    except WebSearchError:
        logger.warning("Web search failed.")
        from fastapi import HTTPException
        raise HTTPException(
            status_code=503,
            detail="The web search service is temporarily unavailable. Please try again."
        )

    except Exception as error:
        logger.error("Search request failed: %s", type(error).__name__)
        from fastapi import HTTPException
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while processing your question."
        )
