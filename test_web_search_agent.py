from web_search_agent import ask_web_search_agent


if __name__ == "__main__":

    question = input("What would you like to search for? ").strip()

    if not question:
        print("Please enter a search question.")

    else:

        print("\nSearching the web...\n")

        response = ask_web_search_agent(question)

        print("ANSWER:\n")
        print(response["answer"])

        print("\nSOURCES:\n")

        for index, result in enumerate(response["results"], start=1):

            print(f"{index}. {result['title']}")
            print(f"URL: {result['url']}")
            print(f"Snippet: {result['snippet']}")
            print("-" * 60)