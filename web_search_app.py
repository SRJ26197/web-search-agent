
import streamlit as st

from web_search_agent import ask_web_search_agent


# Page configuration
st.set_page_config(
    page_title="Web Search Agent",
    page_icon="🌐",
    layout="wide"
)

# App heading
st.title("🌐 Web Search Agent")

st.caption(
    "Ask a question. The agent searches the public web "
    "and displays its sources."
)


# Store search history
if "search_history" not in st.session_state:
    st.session_state.search_history = []


# Search input
question = st.text_input(
    "What would you like to research?",
    placeholder="e.g. Latest developments in agentic AI"
)


# Search button
if st.button(
    "Search",
    type="primary",
    disabled=not question.strip()
):

    status = st.status("Starting search...", expanded=True)

    try:
        status.update(
            label="Searching the web...",
            state="running"
        )

        # Run the web search agent
        response = ask_web_search_agent(question.strip())

        # Save the search results
        st.session_state.search_history.append({
            "question": question.strip(),
            "answer": response["answer"],
            "results": response["results"]
        })

        status.update(
            label="Search completed!",
            state="complete"
        )

    except Exception as error:
        status.update(
            label="Search failed",
            state="error"
        )

        st.error(f"Error: {error}")


# Display previous searches
for item in reversed(st.session_state.search_history):

    st.divider()

    st.subheader(f"Question: {item['question']}")

    # AI-generated summary
    st.markdown("### Summary")
    st.write(item["answer"])

    # Original search results
    st.markdown("### Sources")

    results = item["results"]

    if not results:
        st.info("No structured search results were returned.")

    else:
        for index, result in enumerate(results, start=1):

            title = result.get("title", "Untitled")
            url = result.get("url", "")
            snippet = result.get("snippet", "")

            with st.container(border=True):

                if url:
                    st.markdown(f"**[{title}]({url})**")
                    st.caption(url)
                else:
                    st.markdown(f"**{title}**")

                st.write(snippet)
