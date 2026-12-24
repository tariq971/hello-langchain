
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
# from langchain_ollama import ChatOllama
from tavily import TavilyClient
# from langchain_tavily import TavilySearch


tavily=TavilyClient()

@tool
def search(query: str) -> str:
    """
    Search for information on the internet.

    Args:
        query: The search query.

    Returns:
        The search result.
    """
    print(f"Searching for: {query}")
    # return "Tokyo weather is sunny"
    return tavily.search(query=query)

# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# llm=ChatOllama(temperature=0,model="gemma3:270m")
tools = [search]
# tools=[TavilySearch()]

agent = create_agent(
    model=llm,
    tools=tools
)


def main():
    print("Hello from langchain_course")

    result = agent.invoke({
        "messages": [
            HumanMessage(content="Search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details")
        ]
    })

    print(result)


if __name__ == "__main__":
    main()
