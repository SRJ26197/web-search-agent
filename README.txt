WEB SEARCH AGENT — QUICK SETUP

Files
-----
web_search_agent.py       Search tool + Groq/LangGraph agent
test_web_search_agent.py  Command-line test
web_search_app.py         Optional Streamlit interface
requirements_additions.txt  Additional dependency

Setup in your existing project
------------------------------
1. Copy these files into your existing ai-file-analyser project folder.
   Do not replace your existing app.py.

2. Activate your existing virtual environment in Command Prompt:
   venv\Scripts\activate.bat

3. Install the additional search package:
   py -m pip install ddgs

4. Make sure your GROQ_API_KEY is set in this terminal:
   set GROQ_API_KEY=your_actual_key

   Do not share the key or commit it to GitHub.

5. Test the agent:
   py test_web_search_agent.py

6. Optional Streamlit UI:
   streamlit run web_search_app.py

How it works
------------
The agent uses the existing Groq-compatible ChatOpenAI setup and LangGraph's
create_agent. Its web_search tool uses the DDGS package to search public web
results. The agent summarizes the returned snippets and includes source URLs.

Notes
-----
- This is a lightweight prototype; search availability and result quality depend
  on the public search provider and network access.
- Search snippets are not a substitute for opening and verifying source pages.
- Do not use this agent to submit confidential company information to public
  search services.
